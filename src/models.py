import torch
import torch.nn as nn


class CNNBackbone(nn.Module):
    def __init__(self, in_channels: int = 2) -> None:
        super(CNNBackbone, self).__init__()

        def conv_block(
            in_channels: int,
            out_channels: int,
            kernel_size: int,
            stride: int,
            dropout: float,
        ) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=kernel_size // 2,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Dropout2d(dropout),
            )

        self.features = nn.Sequential(
            conv_block(in_channels, 64, 7, 2, 0.2),
            conv_block(64, 128, 5, 2, 0.2),
            conv_block(128, 256, 5, 2, 0.2),
            conv_block(256, 256, 3, 1, 0.2),
            conv_block(256, 512, 3, 2, 0.2),
            conv_block(512, 512, 3, 1, 0.2),
            conv_block(512, 512, 3, 2, 0.2),
            conv_block(512, 512, 3, 1, 0.2),
            conv_block(512, 1024, 3, 2, 0.2),
        )

        self.channel_reduction = nn.Conv2d(1024, 256, kernel_size=1, bias=False)

        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 3 * 10, 1024),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)  # (B, 1024, 3, 10)
        x = self.channel_reduction(x)  # (B, 256, 3, 10)
        x = self.proj(x)  # (B, 1024)
        return x


class DeepVO(nn.Module):
    CNN_FEATURE_DIM: int = 1024
    LSTM_HIDDEN_UNITS: int = 1000
    LSTM_LAYERS: int = 2
    POSE_DIM: int = 6

    def __init__(self, in_channels: int = 2, dropout: float = 0.5) -> None:
        super(DeepVO, self).__init__()

        self.cnn = CNNBackbone(in_channels)
        self.lstm = nn.LSTM(
            input_size=self.CNN_FEATURE_DIM,
            hidden_size=self.LSTM_HIDDEN_UNITS,
            num_layers=self.LSTM_LAYERS,
            batch_first=True,
            dropout=dropout if self.LSTM_LAYERS > 1 else 0.0,
        )

        self.regressor = nn.Linear(self.LSTM_HIDDEN_UNITS, self.POSE_DIM)

        self.__init_weights()

    def __init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                nn.init.zeros_(param.data)

    def init_hidden(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.zeros(
            self.LSTM_LAYERS, batch_size, self.LSTM_HIDDEN_UNITS, device=device
        )
        c = torch.zeros(
            self.LSTM_LAYERS, batch_size, self.LSTM_HIDDEN_UNITS, device=device
        )
        return (h, c)

    def forward(
        self, x: torch.Tensor, hidden: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch_size, seq_len, channels, height, width = x.shape

        x = x.view(batch_size * seq_len, channels, height, width)
        x = self.cnn(x)  # (B*seq_len, CNN_FEATURE_DIM)
        x = x.view(
            batch_size, seq_len, self.CNN_FEATURE_DIM
        )  # (B, seq_len, CNN_FEATURE_DIM)

        if hidden is None:
            hidden = self.init_hidden(batch_size, x.device)

        lstm_out, hidden = self.lstm(x, hidden)  # (B, seq_len, LSTM_HIDDEN_UNITS)

        poses = self.regressor(lstm_out)  # (B, seq_len, POSE_DIM)

        return poses, hidden


class PoseLoss(nn.Module):
    def __init__(self, rotation_weight: float = 100.0) -> None:
        super(PoseLoss, self).__init__()
        self.rotation_weight = rotation_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        t_pred, r_pred = pred[..., :3], pred[..., 3:]
        t_target, r_target = target[..., :3], target[..., 3:]

        translation_loss = torch.mean((t_pred - t_target) ** 2)
        rotation_loss = torch.mean((r_pred - r_target) ** 2)

        total_loss = translation_loss + self.rotation_weight * rotation_loss
        return total_loss
