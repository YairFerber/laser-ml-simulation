import torch
import torch.nn as nn
import torch.nn.functional as F

# Dynamic device selection for cross-platform portability
def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')

device = get_device()


class DoubleConv1D(nn.Module):
    """(Conv1D -> BatchNorm -> ReLU) * 2"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.net(x)


class UNet1D(nn.Module):
    """
    1D U-Net for Pulse Shape Prediction.
    Takes the 8192-bin normalized pulse, target energy, and duration as inputs.
    """
    def __init__(self, seq_len=8192):
        super().__init__()
        
        # We input 3 channels:
        # Channel 0: Normalized Intensity array (8192 bins)
        # Channel 1: Target Energy (scalar repeated 8192 times)
        # Channel 2: Total Duration (scalar repeated 8192 times)
        
        # Encoder (Downsampling)
        self.conv1 = DoubleConv1D(3, 32)
        self.pool1 = nn.MaxPool1d(2)
        
        self.conv2 = DoubleConv1D(32, 64)
        self.pool2 = nn.MaxPool1d(2)
        
        self.conv3 = DoubleConv1D(64, 128)
        self.pool3 = nn.MaxPool1d(2)
        
        self.conv4 = DoubleConv1D(128, 256)
        self.pool4 = nn.MaxPool1d(2)
        
        # Bottleneck
        self.bottleneck = DoubleConv1D(256, 512)
        
        # Decoder (Upsampling)
        self.upconv4 = nn.ConvTranspose1d(512, 256, kernel_size=2, stride=2)
        self.dconv4 = DoubleConv1D(512, 256) # 256 from encoder + 256 from upconv
        
        self.upconv3 = nn.ConvTranspose1d(256, 128, kernel_size=2, stride=2)
        self.dconv3 = DoubleConv1D(256, 128)
        
        self.upconv2 = nn.ConvTranspose1d(128, 64, kernel_size=2, stride=2)
        self.dconv2 = DoubleConv1D(128, 64)
        
        self.upconv1 = nn.ConvTranspose1d(64, 32, kernel_size=2, stride=2)
        self.dconv1 = DoubleConv1D(64, 32)
        
        # Final output (1 channel for the predicted AWG seed pulse)
        self.final_conv = nn.Conv1d(32, 1, kernel_size=1)

    def forward(self, intensity, condition_energy, condition_dt):
        """
        intensity: [B, 1, 8192]
        condition_energy: [B, 1]
        condition_dt: [B, 1]
        """
        B, _, L = intensity.shape
        
        # Create condition channels by repeating the scalar values across the sequence length
        E_channel = condition_energy.unsqueeze(-1).repeat(1, 1, L) # [B, 1, 8192]
        dt_channel = condition_dt.unsqueeze(-1).repeat(1, 1, L)    # [B, 1, 8192]
        
        # Concatenate inputs: [B, 3, 8192]
        x = torch.cat([intensity, E_channel, dt_channel], dim=1)
        
        # Encoder
        x1 = self.conv1(x)
        x2 = self.conv2(self.pool1(x1))
        x3 = self.conv3(self.pool2(x2))
        x4 = self.conv4(self.pool3(x3))
        
        # Bottleneck
        x5 = self.bottleneck(self.pool4(x4))
        
        # Decoder with skip connections
        up4 = self.upconv4(x5)
        up4 = torch.cat([up4, x4], dim=1)
        d4 = self.dconv4(up4)
        
        up3 = self.upconv3(d4)
        up3 = torch.cat([up3, x3], dim=1)
        d3 = self.dconv3(up3)
        
        up2 = self.upconv2(d3)
        up2 = torch.cat([up2, x2], dim=1)
        d2 = self.dconv2(up2)
        
        up1 = self.upconv1(d2)
        up1 = torch.cat([up1, x1], dim=1)
        d1 = self.dconv1(up1)
        
        out = self.final_conv(d1)
        
        # AWG seed outputs positive voltage/intensity, so use ReLU
        return F.relu(out)
