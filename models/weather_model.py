import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional

from .dual_unet import DualUNet
from .swin_moe_core import SwinMoECore


class WeatherPredictionModel(nn.Module):
    """
    Complete Weather Prediction Model using Dual U-Net + Swin Transformer MoE
    
    Architecture:
    1. Dual U-Net: (70, 721, 1440) x2 -> (560, 180, 360) [Downsampling + Fusion]
    2. Swin MoE: (560, 180, 360) -> (560, 180, 360) [Feature Processing]
    3. U-Net Decoder: (560, 180, 360) -> (560, 721, 1440) [Upsampling]
    4. FC Layer: (560, 721, 1440) -> (70, 721, 1440) [Final Prediction]
    """
    
    def __init__(self,
                 # Input/Output dimensions
                 input_channels: int = 70,
                 output_channels: int = None,  # 新增：输出通道数（如果为None则为input_channels//2）
                 input_height: int = 721,
                 input_width: int = 1440,
                 
                 # U-Net parameters
                 unet_base_channels: int = 64,
                 unet_bilinear: bool = False,
                 
                 # Swin MoE parameters
                 swin_num_blocks: int = 48,
                 swin_num_heads: int = 20,
                 swin_window_size: int = 12,
                 swin_mlp_ratio: float = 4.0,
                 swin_drop_path_rate: float = 0.1,
                 
                 # MoE parameters
                 moe_blocks: Optional[list] = None,
                 num_local_experts: int = 4,
                 top_value: int = 2,
                 capacity_factor: float = 1.25,
                 cosine_router: bool = False,
                 normalize_gate: bool = False,
                 use_bpr: bool = True,
                 is_gshard_loss: bool = True,
                 gate_noise: float = 1.0,
                 moe_drop: float = 0.0,
                 aux_loss_weight: float = 0.01,
                 
                 # Training parameters
                 use_reconstruction_loss: bool = True,
                 reconstruction_loss_weight: float = 0.1):
        
        super().__init__()

        self.input_channels = input_channels
        self.input_height = input_height
        self.input_width = input_width
        self.use_reconstruction_loss = use_reconstruction_loss
        self.reconstruction_loss_weight = reconstruction_loss_weight

        # 设置输出通道数
        single_timestep_channels = input_channels // 2
        if output_channels is None:
            self.output_channels = single_timestep_channels
        else:
            self.output_channels = output_channels

        # Calculate latitude weights for weighted loss functions
        self._setup_latitude_weights()
        
        # Calculate intermediate dimensions
        self.encoded_height = input_height // 4
        self.encoded_width = input_width // 4
        # Calculate encoded channels based on unet_base_channels
        # Encoder output per UNet: base_channels * 4 + base_channels // 2
        encoded_channels_per_unet = unet_base_channels * 4 + unet_base_channels // 2
        self.encoded_channels = encoded_channels_per_unet * 2  # Dual U-Net fusion
        
        # Stage 1: Dual U-Net for downsampling and fusion
        # DualUNet processes two time steps separately, each with input_channels/2 channels
        single_timestep_channels = input_channels // 2
        self.dual_unet = DualUNet(
            n_channels=single_timestep_channels,
            base_channels=unet_base_channels,
            bilinear=unet_bilinear,
            output_height=input_height,
            output_width=input_width
        )
        
        # Stage 2: Swin Transformer MoE for feature processing
        if moe_blocks is None:
            # Use MoE in all blocks by default
            moe_blocks = list(range(swin_num_blocks))
        
        self.swin_moe = SwinMoECore(
            input_resolution=(self.encoded_height, self.encoded_width),
            embed_dim=self.encoded_channels,
            num_blocks=swin_num_blocks,
            num_heads=swin_num_heads,
            window_size=swin_window_size,
            mlp_ratio=swin_mlp_ratio,
            drop_path_rate=swin_drop_path_rate,
            moe_blocks=moe_blocks,
            num_local_experts=num_local_experts,
            top_value=top_value,
            capacity_factor=capacity_factor,
            cosine_router=cosine_router,
            normalize_gate=normalize_gate,
            use_bpr=use_bpr,
            is_gshard_loss=is_gshard_loss,
            gate_noise=gate_noise,
            moe_drop=moe_drop,
            aux_loss_weight=aux_loss_weight
        )
        
        # Stage 3: Upsampling back to original spatial resolution
        # Scale upsample channels based on encoded_channels
        upsample_mid_channels = min(self.encoded_channels, 128)
        upsample_out_channels = min(upsample_mid_channels // 2, 64)

        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(self.encoded_channels, upsample_mid_channels, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(upsample_mid_channels),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(upsample_mid_channels, upsample_out_channels, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(upsample_out_channels),
            nn.ReLU(inplace=True)
        )

        # Stage 4: Final prediction layer
        # 使用 self.output_channels 而不是 single_timestep_channels
        self.final_conv = nn.Sequential(
            nn.Conv2d(upsample_out_channels, upsample_out_channels // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(upsample_out_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(upsample_out_channels // 2, self.output_channels, kernel_size=1)
        )

        # Optional: Additional residual connection
        self.use_residual = True
        if self.use_residual:
            self.residual_proj = nn.Conv2d(single_timestep_channels, self.output_channels, kernel_size=1)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _setup_latitude_weights(self):
        """Setup latitude weights for weighted loss functions"""
        # ERA5 data: 721 latitude points from 90°N to -90°S
        # Latitude grid: equally spaced from 90 to -90 degrees
        lat_degrees = torch.linspace(90, -90, self.input_height)  # (721,)
        lat_radians = torch.deg2rad(lat_degrees)
        
        # Calculate cosine weights (area weighting for spherical coordinates)
        cos_weights = torch.cos(lat_radians)  # (721,)
        
        # Normalize weights so they sum to the number of latitude points
        cos_weights = cos_weights / cos_weights.mean()
        
        # Reshape for broadcasting: (1, 1, H, 1) for (B, C, H, W) tensors
        self.register_buffer('latitude_weights', cos_weights.view(1, 1, -1, 1))
    
    def _compute_weighted_rmse(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute latitude-weighted RMSE loss
        
        Args:
            prediction: Predicted tensor of shape (B, C, H, W)
            target: Target tensor of shape (B, C, H, W)
        
        Returns:
            Weighted RMSE loss (scalar)
        """
        # Compute squared differences
        squared_diff = (prediction - target) ** 2  # (B, C, H, W)
        
        # Apply latitude weights: latitude_weights shape is (1, 1, H, 1)
        weighted_squared_diff = squared_diff * self.latitude_weights  # (B, C, H, W)
        
        # Calculate weighted mean
        # Sum over spatial dimensions and normalize by total weight
        total_weighted_error = torch.sum(weighted_squared_diff, dim=(2, 3))  # (B, C)
        total_weights = torch.sum(self.latitude_weights, dim=(2, 3))  # (1, 1)
        
        # Average across batch and channels, then take square root
        weighted_mse = torch.mean(total_weighted_error / total_weights)  # scalar
        weighted_rmse = torch.sqrt(weighted_mse + 1e-8)  # Add epsilon for numerical stability
        
        return weighted_rmse
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
    
    def forward(self, x_t_minus_1: torch.Tensor, x_t: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass for weather prediction
        
        Args:
            x_t_minus_1: Weather data at time t-1, shape (B, 70, 721, 1440)
            x_t: Weather data at time t, shape (B, 70, 721, 1440)
        
        Returns:
            Dictionary containing:
                - 'prediction': Predicted weather at t+1, shape (B, 70, 721, 1440)
                - 'aux_loss': Auxiliary loss from MoE routing
                - 'reconstruction': Optional reconstruction loss (if enabled)
        """
        # Handle 5D input tensor by removing dimension 1
        if x_t_minus_1.dim() == 5:
            x_t_minus_1 = x_t_minus_1.squeeze(1)  # (B, 70, H, W)
        if x_t.dim() == 5:
            x_t = x_t.squeeze(1)  # (B, 70, H, W)
            
        batch_size = x_t.shape[0]
        
        # Stage 1: Dual U-Net encoding and fusion
        fused_features, reconstruction = self.dual_unet(x_t_minus_1, x_t)
        # fused_features: (B, 560, 180, 360)
        # reconstruction: (B, 70, 721, 1440) - optional for training
        
        # Stage 2: Swin Transformer MoE processing
        processed_features, aux_loss = self.swin_moe(fused_features)
        # processed_features: (B, 560, 180, 360)
        
        # Stage 3: Upsample to original spatial resolution
        upsampled = self.upsample(processed_features)
        # upsampled: (B, 256, 721, 1440) after proper upsampling
        
        # Ensure exact target size
        if upsampled.shape[-2:] != (self.input_height, self.input_width):
            upsampled = F.interpolate(
                upsampled, 
                size=(self.input_height, self.input_width), 
                mode='bilinear', 
                align_corners=False
            )
        
        # Stage 4: Final prediction
        prediction = self.final_conv(upsampled)
        # prediction: (B, 70, 721, 1440)
        
        # Optional: Add residual connection
        if self.use_residual:
            residual = self.residual_proj(x_t)
            prediction = prediction + residual
        
        # Prepare output dictionary
        output = {
            'prediction': prediction,
            'aux_loss': aux_loss
        }
        
        # Add reconstruction if enabled (for training)
        if self.use_reconstruction_loss:
            output['reconstruction'] = reconstruction
        
        return output
    
    def predict(self, x_t_minus_1: torch.Tensor, x_t: torch.Tensor) -> torch.Tensor:
        """
        Simple prediction interface for inference
        
        Args:
            x_t_minus_1: Weather data at time t-1
            x_t: Weather data at time t
        
        Returns:
            Predicted weather data at time t+1
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(x_t_minus_1, x_t)
            return output['prediction']
    
    def compute_loss(self, 
                    prediction: torch.Tensor, 
                    target: torch.Tensor,
                    aux_loss: torch.Tensor,
                    reconstruction: Optional[torch.Tensor] = None,
                    target_for_reconstruction: Optional[torch.Tensor] = None,
                    loss_fn: str = 'mse') -> Dict[str, torch.Tensor]:
        """
        Compute the total loss
        
        Args:
            prediction: Model prediction
            target: Ground truth target
            aux_loss: Auxiliary loss from MoE
            reconstruction: Optional reconstruction output
            target_for_reconstruction: Target for reconstruction loss
            loss_fn: Loss function type ('mse', 'l1', 'huber')
        
        Returns:
            Dictionary of losses
        """
        losses = {}
        
        # Main prediction loss
        if loss_fn == 'mse':
            prediction_loss = F.mse_loss(prediction, target)
        elif loss_fn == 'l1':
            prediction_loss = F.l1_loss(prediction, target)
        elif loss_fn == 'huber':
            prediction_loss = F.huber_loss(prediction, target)
        elif loss_fn == 'weighted_rmse':
            prediction_loss = self._compute_weighted_rmse(prediction, target)
        else:
            raise ValueError(f"Unknown loss function: {loss_fn}")
        
        losses['prediction_loss'] = prediction_loss
        losses['aux_loss'] = aux_loss
        
        # Optional reconstruction loss
        if (self.use_reconstruction_loss and 
            reconstruction is not None and 
            target_for_reconstruction is not None):
            if loss_fn == 'mse':
                recon_loss = F.mse_loss(reconstruction, target_for_reconstruction)
            elif loss_fn == 'l1':
                recon_loss = F.l1_loss(reconstruction, target_for_reconstruction)
            elif loss_fn == 'huber':
                recon_loss = F.huber_loss(reconstruction, target_for_reconstruction)
            elif loss_fn == 'weighted_rmse':
                recon_loss = self._compute_weighted_rmse(reconstruction, target_for_reconstruction)
            
            losses['reconstruction_loss'] = recon_loss * self.reconstruction_loss_weight
        else:
            losses['reconstruction_loss'] = torch.tensor(0.0, device=prediction.device)
        
        # Total loss
        total_loss = (losses['prediction_loss'] + 
                     losses['aux_loss'] + 
                     losses['reconstruction_loss'])
        
        losses['total_loss'] = total_loss
        
        return losses
    
    def get_num_parameters(self) -> Dict[str, int]:
        """Get number of parameters in each component"""
        dual_unet_params = sum(p.numel() for p in self.dual_unet.parameters())
        swin_moe_params = sum(p.numel() for p in self.swin_moe.parameters())
        upsample_params = sum(p.numel() for p in self.upsample.parameters())
        final_conv_params = sum(p.numel() for p in self.final_conv.parameters())
        
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'dual_unet': dual_unet_params,
            'swin_moe': swin_moe_params,
            'upsample': upsample_params,
            'final_conv': final_conv_params,
            'total': total_params,
            'trainable': trainable_params
        }
    
    def get_moe_expert_stats(self):
        """获取MoE专家使用统计"""
        return self.swin_moe.get_all_moe_stats()
    
    def print_moe_expert_stats(self):
        """打印MoE专家使用统计"""
        return self.swin_moe.print_all_moe_stats()
    
    def evaluate_expert_balance(self):
        """
        评估专家选择是否均衡
        
        Returns:
            dict: 包含平衡性指标和建议的字典
        """
        stats = self.get_moe_expert_stats()
        if not stats or 'summary' not in stats:
            return {
                'status': 'no_moe_data',
                'message': 'MoE未启用或无统计数据',
                'suggestions': ['确认MoE已正确启用', '运行一些批次后再检查']
            }
        
        summary = stats['summary']
        normalized_entropy = summary['avg_normalized_entropy']
        load_balance_cv = summary['avg_load_balance_cv']
        
        # 定义平衡性阈值
        entropy_threshold_good = 0.8  # 熵 > 0.8 表示很均衡
        entropy_threshold_fair = 0.6  # 熵 > 0.6 表示较均衡
        cv_threshold_good = 0.3       # CV < 0.3 表示负载很均衡
        cv_threshold_fair = 0.5       # CV < 0.5 表示负载较均衡
        
        # 评估平衡性
        balance_score = 0
        messages = []
        suggestions = []
        
        if normalized_entropy >= entropy_threshold_good:
            balance_score += 2
            messages.append(f"专家选择熵很高 ({normalized_entropy:.3f})，表示选择很均衡")
        elif normalized_entropy >= entropy_threshold_fair:
            balance_score += 1
            messages.append(f"专家选择熵较高 ({normalized_entropy:.3f})，表示选择较均衡")
        else:
            messages.append(f"专家选择熵较低 ({normalized_entropy:.3f})，可能存在不均衡")
            suggestions.extend([
                "增加gate_noise参数来增加选择的随机性",
                "调整capacity_factor参数来改变负载分配",
                "棃查top_value设置是否合理"
            ])
        
        if load_balance_cv <= cv_threshold_good:
            balance_score += 2
            messages.append(f"负载均衡CV很低 ({load_balance_cv:.3f})，表示负载分布很均衡")
        elif load_balance_cv <= cv_threshold_fair:
            balance_score += 1
            messages.append(f"负载均衡CV较低 ({load_balance_cv:.3f})，表示负载分布较均衡")
        else:
            messages.append(f"负载均衡CV较高 ({load_balance_cv:.3f})，存在明显的负载不均衡")
            suggestions.extend([
                "考虑增加aux_loss_weight来强化均衡约束",
                "检查是否需要调整专家数量或top_value"
            ])
        
        # 综合评估
        if balance_score >= 3:
            status = 'excellent'
            status_msg = '专家选择非常均衡'
        elif balance_score >= 2:
            status = 'good'
            status_msg = '专家选择较为均衡'
        elif balance_score >= 1:
            status = 'fair'
            status_msg = '专家选择尚可接受，但有改进空间'
        else:
            status = 'poor'
            status_msg = '专家选择不均衡，需要调整参数'
        
        return {
            'status': status,
            'message': status_msg,
            'balance_score': balance_score,
            'metrics': {
                'normalized_entropy': normalized_entropy,
                'load_balance_cv': load_balance_cv,
                'total_moe_layers': summary['total_moe_layers']
            },
            'details': messages,
            'suggestions': suggestions
        }


if __name__ == "__main__":
    # Test the complete weather prediction model
    print("Testing Weather Prediction Model...")
    
    # Create model with reduced parameters for testing
    model = WeatherPredictionModel(
        input_channels=70,
        input_height=721,
        input_width=1440,
        swin_num_blocks=6,  # Reduced for testing
        swin_num_heads=20,
        swin_window_size=12,
        moe_blocks=[0, 2, 4],  # Use MoE in half the blocks
        num_local_experts=2,   # Reduced for testing
        top_value=1,
        use_reconstruction_loss=True
    )
    
    # Create dummy inputs
    batch_size = 2
    x_t_minus_1 = torch.randn(batch_size, 70, 721, 1440)
    x_t = torch.randn(batch_size, 70, 721, 1440)
    target = torch.randn(batch_size, 70, 721, 1440)
    
    print(f"Input shapes: {x_t_minus_1.shape}, {x_t.shape}")
    print(f"Target shape: {target.shape}")
    
    # Test forward pass
    print("\nTesting forward pass...")
    with torch.no_grad():
        output = model(x_t_minus_1, x_t)
        
        print(f"Prediction shape: {output['prediction'].shape}")
        print(f"Auxiliary loss: {output['aux_loss'].item():.6f}")
        if 'reconstruction' in output:
            print(f"Reconstruction shape: {output['reconstruction'].shape}")
    
    # Test loss computation
    print("\nTesting loss computation...")
    losses = model.compute_loss(
        prediction=output['prediction'],
        target=target,
        aux_loss=output['aux_loss'],
        reconstruction=output.get('reconstruction'),
        target_for_reconstruction=x_t,  # Use current time as reconstruction target
        loss_fn='mse'
    )
    
    for loss_name, loss_value in losses.items():
        print(f"{loss_name}: {loss_value.item():.6f}")
    
    # Test simple prediction interface
    print("\nTesting prediction interface...")
    prediction = model.predict(x_t_minus_1, x_t)
    print(f"Simple prediction shape: {prediction.shape}")
    
    # Show parameter counts
    print("\nModel parameter counts:")
    param_counts = model.get_num_parameters()
    for component, count in param_counts.items():
        print(f"{component}: {count:,}")
    
    print("\nWeather Prediction Model test completed successfully!")