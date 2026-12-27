import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""
    
    def __init__(self, in_channels: int, out_channels: int, mid_channels: int = None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # Handle 5D input tensor by removing dimension 1 and reshaping to 4D
        if x.dim() == 5:
            B, _, C, H, W = x.shape  # (B, 1, 70, H, W)
            x = x.squeeze(1)  # (B, 70, H, W)
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv"""

    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = True):
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        # if you have padding issues, see
        # https://github.com/HaiyongJiang/U-Net-Pytorch-Unstructured-Buggy/commit/0e854509c2cea854e247a9c615f175f76fbb2e3a
        # https://github.com/xiaopeng-liao/Pytorch-UNet/commit/8ebac70e633bac59fc22bb5195e513d5832fb3bd
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNetEncoder(nn.Module):
    """
    U-Net Encoder that downsamples input by 4x
    """

    def __init__(self,
                 n_channels: int = 70,
                 base_channels: int = 64,
                 bilinear: bool = False):
        super(UNetEncoder, self).__init__()
        self.n_channels = n_channels
        self.bilinear = bilinear
        self.base_channels = base_channels

        # Calculate output channels
        self.output_channels = base_channels * 4 + base_channels // 2

        self.inc = DoubleConv(n_channels, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)  # /2
        self.down2 = Down(base_channels * 2, base_channels * 4)  # /4

        # Final convolution to get desired channel count
        self.final_conv = nn.Conv2d(base_channels * 4, self.output_channels, kernel_size=1)

    def forward(self, x):
        """
        Forward pass through encoder

        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Encoded tensor of shape (B, output_channels, H/4, W/4)
        """
        # Initial convolution
        x1 = self.inc(x)  # (B, base_channels, H, W)

        # Downsample
        x2 = self.down1(x1)  # (B, base_channels*2, H/2, W/2)
        x3 = self.down2(x2)  # (B, base_channels*4, H/4, W/4)

        # Final convolution to get target channels
        out = self.final_conv(x3)  # (B, output_channels, H/4, W/4)

        return out


class UNetDecoder(nn.Module):
    """
    U-Net Decoder that upsamples input from (560, H/4, W/4) to (output_channels, H, W)
    """

    def __init__(self,
                 n_channels: int = 560,
                 output_channels: int = 70,
                 base_channels: int = 256,
                 bilinear: bool = False,
                 output_height: int = 721,
                 output_width: int = 1440):
        super(UNetDecoder, self).__init__()
        self.n_channels = n_channels
        self.output_channels = output_channels
        self.bilinear = bilinear
        self.output_height = output_height
        self.output_width = output_width
        
        factor = 2 if bilinear else 1
        
        # Initial conv to reduce channels
        self.init_conv = DoubleConv(n_channels, base_channels * 4)
        
        # Upsampling layers
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            DoubleConv(base_channels * 4, base_channels * 2)
        )
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            DoubleConv(base_channels * 2, base_channels)
        )
        
        # Final upsampling to target resolution
        # From 720x1440 to 721x1440 (close enough, will interpolate)
        self.final_up = nn.Sequential(
            DoubleConv(base_channels, base_channels // 2),
            OutConv(base_channels // 2, output_channels)
        )

    def forward(self, x):
        """
        Forward pass through decoder

        Args:
            x: Input tensor of shape (B, 560, H/4, W/4)

        Returns:
            Decoded tensor of shape (B, output_channels, H, W)
        """
        # Initial processing
        x = self.init_conv(x)  # (B, 1024, H/4, W/4)

        # Upsample
        x = self.up1(x)  # (B, 512, H/2, W/2)
        x = self.up2(x)  # (B, 256, H, W)

        # Final processing
        x = self.final_up(x)  # (B, output_channels, H, W)

        # Interpolate to exact target size if needed
        x = F.interpolate(x, size=(self.output_height, self.output_width), mode='bilinear', align_corners=False)

        return x


class DualUNet(nn.Module):
    """
    Dual U-Net architecture for processing two time steps

    Takes two inputs of shape (n_channels, H, W) and outputs two encoded features
    of shape (280, H/4, W/4) each, which are then concatenated to (560, H/4, W/4)
    """

    def __init__(self,
                 n_channels: int = 70,
                 base_channels: int = 64,
                 bilinear: bool = False,
                 output_height: int = 721,
                 output_width: int = 1440):
        super(DualUNet, self).__init__()

        # Two separate U-Net encoders
        self.unet1 = UNetEncoder(n_channels, base_channels, bilinear)
        self.unet2 = UNetEncoder(n_channels, base_channels, bilinear)

        # Calculate encoded channels (depends on base_channels)
        # Encoder output: base_channels * 4 + base_channels // 2
        encoded_channels_per_unet = base_channels * 4 + base_channels // 2
        fused_channels = encoded_channels_per_unet * 2

        # Single decoder for reconstruction
        self.decoder = UNetDecoder(
            n_channels=fused_channels,
            output_channels=n_channels,
            base_channels=base_channels * 2,  # Scale with base_channels
            bilinear=bilinear,
            output_height=output_height,
            output_width=output_width
        )

    def forward_encoder(self, x1, x2):
        """
        Forward pass through encoders only
        
        Args:
            x1: Input tensor at time t-1, shape (B, 70, 721, 1440)
            x2: Input tensor at time t, shape (B, 70, 721, 1440)
            
        Returns:
            Concatenated encoded features of shape (B, 560, 180, 360)
        """
        # Encode both inputs
        encoded1 = self.unet1(x1)  # (B, 280, 180, 360)
        encoded2 = self.unet2(x2)  # (B, 280, 180, 360)
        
        # Concatenate along channel dimension
        fused_features = torch.cat([encoded1, encoded2], dim=1)  # (B, 560, 180, 360)
        
        return fused_features

    def forward_decoder(self, fused_features):
        """
        Forward pass through decoder only
        
        Args:
            fused_features: Concatenated features of shape (B, 560, 180, 360)
            
        Returns:
            Decoded output of shape (B, 70, 721, 1440)
        """
        return self.decoder(fused_features)

    def forward(self, x1, x2):
        """
        Full forward pass
        
        Args:
            x1: Input tensor at time t-1, shape (B, 70, 721, 1440)
            x2: Input tensor at time t, shape (B, 70, 721, 1440)
            
        Returns:
            tuple: (fused_features, reconstructed_output)
                fused_features: (B, 560, 180, 360)
                reconstructed_output: (B, 70, 721, 1440)
        """
        # Encode
        fused_features = self.forward_encoder(x1, x2)
        
        # Decode (optional, for training with reconstruction loss)
        reconstructed = self.forward_decoder(fused_features)
        
        return fused_features, reconstructed


if __name__ == "__main__":
    # Test the dual U-Net
    print("Testing Dual U-Net...")
    
    # Create model
    model = DualUNet(n_channels=70, base_channels=64)
    
    # Create dummy inputs
    batch_size = 2
    x1 = torch.randn(batch_size, 70, 721, 1440)
    x2 = torch.randn(batch_size, 70, 721, 1440)
    
    print(f"Input shapes: {x1.shape}, {x2.shape}")
    
    # Test encoder only
    with torch.no_grad():
        fused_features = model.forward_encoder(x1, x2)
        print(f"Fused features shape: {fused_features.shape}")
        
        # Test decoder
        reconstructed = model.forward_decoder(fused_features)
        print(f"Reconstructed shape: {reconstructed.shape}")
        
        # Test full forward
        fused, recon = model.forward(x1, x2)
        print(f"Full forward - Fused: {fused.shape}, Reconstructed: {recon.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    print("Dual U-Net test completed successfully!")