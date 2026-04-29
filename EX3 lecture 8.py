# Bài tập 3: FCN Block trong PyTorch
import torch
import torch.nn as nn

class FCNDecoderBlock(nn.Module):
    """
    FCN Decoder Block
    
    Architecture:
    - Transposed Convolution (upsample x2)
    - Two Conv2d layers with ReLU activation
    """
    
    def __init__(self, in_channels, out_channels):
        """
        Args:
            in_channels: số channels đầu vào
            out_channels: số channels đầu ra sau conv blocks
        """
        super(FCNDecoderBlock, self).__init__()
        
       
        self.upsample = nn.ConvTranspose2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=2,
            stride=2
        )
        
     
        self.conv1 = nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=1
        )
        self.relu1 = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=1
        )
        self.relu2 = nn.ReLU(inplace=True)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: input tensor [batch, in_channels, H, W]
        
        Returns:
            output tensor [batch, out_channels, 2H, 2W]
        """
        
        x = self.upsample(x)  
        
     
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.conv2(x)
        x = self.relu2(x)
        
        return x


class SimpleFCN(nn.Module):
    """
    Simple Fully Convolutional Network for Semantic Segmentation
    """
    
    def __init__(self, num_classes=3, input_channels=3):
        super(SimpleFCN, self).__init__()
        
        
        self.enc1 = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # H/2
        )
        
        self.enc2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # H/4
        )
        
        self.enc3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # H/8
        )
        
       
        self.decoder1 = FCNDecoderBlock(256, 128)  # H/8 -> H/4
        self.decoder2 = FCNDecoderBlock(128, 64)   # H/4 -> H/2
        self.decoder3 = FCNDecoderBlock(64, 64)    # H/2 -> H
        
       
        self.classifier = nn.Conv2d(64, num_classes, kernel_size=1)
    
    def forward(self, x):
       
        x1 = self.enc1(x)   # [B, 64, H/2, W/2]
        x2 = self.enc2(x1)  # [B, 128, H/4, W/4]
        x3 = self.enc3(x2)  # [B, 256, H/8, W/8]
        
        
        x = self.decoder1(x3)  # [B, 128, H/4, W/4]
        x = self.decoder2(x)   # [B, 64, H/2, W/2]
        x = self.decoder3(x)   # [B, 64, H, W]
        
        
        logits = self.classifier(x)  # [B, num_classes, H, W]
        
        return logits



def test_fcn_block():
    print("\n" + "=" * 60)
    print("KẾT QUẢ BÀI TẬP 3: FCN Block in PyTorch")
    print("=" * 60)
    
    print("\n1. Testing FCNDecoderBlock:")
    print("-" * 40)
    
    decoder_block = FCNDecoderBlock(in_channels=256, out_channels=128)
    test_input = torch.randn(1, 256, 28, 28)  # Batch=1, C=256, H=28, W=28
    test_output = decoder_block(test_input)
    
    print(f"Input shape:  {test_input.shape}")
    print(f"Output shape: {test_output.shape}")
    print(f"✓ Spatial size doubled: 28 → {test_output.shape[2]}")
    
   
    print("\n2. Testing SimpleFCN Model:")
    print("-" * 40)
    
    model = SimpleFCN(num_classes=3, input_channels=3)
    img_input = torch.randn(1, 3, 224, 224)
    logits = model(img_input)
    
    print(f"Input image shape:  {img_input.shape}")
    print(f"Output logits shape: {logits.shape}")
    print(f"Prediction mask shape: {logits.shape[1]} classes at each pixel")
    
   
    print("\n3. Model Architecture Summary:")
    print("-" * 40)
    print(model)
    
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print("\n4. Model Statistics:")
    print("-" * 40)
    print(f"Total parameters:     {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    print("\n" + "=" * 60)
    print(" FCN Block hoạt động chính xác!")
    print(" Upsample với stride=2, kernel_size=2")
    print(" Conv layers với kernel=3, padding=1")
    print("=" * 60)


if __name__ == "__main__":
    test_fcn_block()