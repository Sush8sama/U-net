from collections import OrderedDict
import torch
import torch.nn as nn
import torch.nn.functional as F


""" 
DoubleConv: Two (Conv2d → BatchNorm → ReLU) blocks for feature extraction. 
Down (Encoder Block): Max pooling followed by DoubleConv to reduce spatial dimensions. 
Up (Decoder Block): Upsampling (bilinear or transposed convolution) + skip connection concatenation + DoubleConv. 
Skip Connections: Concatenates encoder features with decoder features to recover spatial details. 
Final Layer: nn.Conv2d(64, out_channels, kernel_size=1) reduces channels to the desired output (e.g., 1 for binary segmentation). nn.Sigmoid() ensures output is in [0, 1] for binary masks. 

Some comments by me:
- Essentially U net is a great for segmentation tasks. It captures local feature during the downsampling paths. Afterwards it reconstructs the output using the captured features. To ensure that high resolutions features are not lost,
it uses skip connection to concatenate these high resolution features with the low resolution features during the upsampling path. This combines context and details. Another added benefit of this is that it enales earlier learned features
to be reused in later layers. Lastly it also improves Gradient flow during backpropagation by providing shorter paths --> maintaining stronger gradients. Alleviating the vanishing gradient problem.

Sources: 
 - https://eitca.org/artificial-intelligence/eitc-ai-adl-advanced-deep-learning/advanced-computer-vision/advanced-models-for-computer-vision/examination-review-advanced-models-for-computer-vision/how-does-the-u-net-architecture-leverage-skip-connections-to-enhance-the-precision-and-detail-of-semantic-segmentation-outputs-and-why-are-these-connections-important-for-backpropagation/

"""

class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1), # Padding to maintain spatial dimensions --> adds zeros or other values around the input
            #Conv2d essentially applies a dot product between the filter and the input patch. --> feature extraction
            # Other parameters: stride (step size of the filter), 
            # dilation (spacing between kernel elements)--> adds zeros between kernel elements spacing them out to capture larger context, 
            # groups (for grouped convolutions) --> splits input and output channels into groups for separate convolutions/parallel lanes, 
            # bias (whether to include a bias term (additive constant))
            nn.BatchNorm2d(mid_channels),
            # Standardize the output from previous layer --> (x-mean)/sqrt(var + eps) 
            # Then multiply this normalized outut by a learned scale parameter and add a learned shift parameter
            # mean, varience, scale, shift are all learned during training
            # This helps stabilize and accelerate training by reducing internal covariate shift --> makes sure that outputs don't reach extreme values
            nn.ReLU(inplace=True),
            #inplace means it modifies the input directly, saving memory by not allocating new memory for the output
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)
class Down(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels, out_channels):
        # Retaining the most important features while reducing spatial dimensions, reducing computational load and capturing hierarchical features
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2), # Reduces spatial dimensions by a factor of 2
            DoubleConv(in_channels, out_channels)
            # Increase number of output channels using learnable filters to capture different features at different scales.
        )

    def forward(self, x):
        return self.maxpool_conv(x)
    
class Up(nn.Module):
    """Upscaling then double conv"""

    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels --> two upsampeling strategies: bilinear interpolation and transposed convolution
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            # Doubles the spatial dimensions but does not change the number of channels
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
            # Then mix using doubleConv but to avoid too many parameters, we reduce the number of input channels by half using mid_channels during the second convolution
        else:
            self.up = nn.ConvTranspose2d(in_channels , in_channels // 2, kernel_size=2, stride=2)
            # Transposed convolution both upsamples (doubles spatial dimensions) and reduces channels by half
            self.conv = DoubleConv(in_channels, out_channels)
            # Then concatenate and mix using doubleConv
        
    def forward(self, x1, x2):
        x1 = self.up(x1)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        # Calculate differences between the dimensions as they can occur during up/down samplying due to padding choices and calculation.


        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        # does (nearly) symmetric padding so that the dimensions match.
        # padding is [left, right, top, bottom]

        x = torch.cat([x2, x1], dim=1) # Skip connection
        # Concatenate along the channel dimension

        return self.conv(x) # Mix the concatenated features
    
class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super(UNet, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Encoder (Downsampling path)

        self.inc = DoubleConv(in_channels, 64)
        self.Down1 = Down(64, 128)
        self.Down2 = Down(128, 256)
        self.Down3 = Down(256, 512)
        self.Down4 = Down(512, 1024)
            
        #Decoder (Upsampling path)
        self.up1 = Up(1024 + 512, 512) # 1024 (from down4) + 512 (skip from down3)
        self.up2 = Up(512 + 256, 256)  # 512 (from up1) + 256 (skip from down2)
        self.up3 = Up(256 + 128, 128)  # 256
        self.up4 = Up(128 + 64, 64)    # 128

        #Final 1x1 convultion with sigmoid
        self.outc = nn.Conv2d(64, out_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)      # Initial conv
        x2 = self.Down1(x1)   # Down 1
        x3 = self.Down2(x2)   # Down 2
        x4 = self.Down3(x3)   # Down 3
        x5 = self.Down4(x4)   # Down 4 (bottleneck)

        # Decoder with skip connections
        x = self.up1(x5, x4)  # Up 1
        x = self.up2(x, x3)   # Up 2
        x = self.up3(x, x2)   # Up 3
        x = self.up4(x, x1)   # Up 4

        logits = self.outc(x) # Final 1x1 conv
        return self.sigmoid(logits) # Sigmoid for binary segmentation
    


"""
Simple CNN for image classification 
"""
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 64 * 7 * 7) # Flatten the tensor
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x