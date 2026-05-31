import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm


class CNNBackbone(nn.Module):
    def __init__(
        self,
        in_channels: int = 6,
        input_res: tuple[int, int] = (192, 640),
        conv_dropout: float = 0.1,
    ) -> None:
        super(CNNBackbone, self).__init__()

        def conv_block(
            in_channels: int,
            out_channels: int,
            kernel_size: int,
            stride: int,
            padding: int,
            dropout: float,
            relu: bool = True,
        ) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                ),
                nn.ReLU(inplace=True) if relu else nn.Identity(),
                nn.Dropout2d(p=dropout),
            )

        self.features = nn.Sequential(
            conv_block(in_channels, 64, 7, 2, 3, conv_dropout),
            conv_block(64, 128, 5, 2, 2, conv_dropout),
            conv_block(128, 256, 5, 2, 2, conv_dropout),
            conv_block(256, 256, 3, 1, 1, conv_dropout),
            conv_block(256, 512, 3, 2, 1, conv_dropout),
            conv_block(512, 512, 3, 1, 1, conv_dropout),
            conv_block(512, 512, 3, 2, 1, conv_dropout),
            conv_block(512, 512, 3, 1, 1, conv_dropout),
            conv_block(512, 1024, 3, 2, 1, conv_dropout, relu=False),
        )

        self.flatten = nn.Flatten()

        x = torch.zeros(1, in_channels, *input_res)
        self.features_dim = int(np.prod(self.forward(x).size()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.flatten(x)
        return x


class DeepVOF_1(nn.Module):
    def __init__(
        self,
        in_channels: int = 6,
        input_res: tuple[int, int] = (192, 640),
        hidden_units: int = 1000,
        lstm_layers: int = 2,
        pose_dim: int = 6,
        lstm_dropout: float = 0.2,
        conv_dropout: float = 0.1,
    ):
        super(DeepVOF_1, self).__init__()

        self.cnn = CNNBackbone(in_channels, input_res, conv_dropout)

        self.lstm = nn.LSTM(
            input_size=self.cnn.features_dim,
            hidden_size=hidden_units,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )

        self.regressor = nn.Linear(hidden_units, pose_dim)

    def init_hidden(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.zeros(
            self.lstm.num_layers, batch_size, self.lstm.hidden_size, device=device
        )
        c = torch.zeros(
            self.lstm.num_layers, batch_size, self.lstm.hidden_size, device=device
        )
        return (h, c)

    def forward(
        self, x: torch.Tensor, hidden: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch_size, seq_len, channels, height, width = x.shape

        # Reshape from [batch_size, seq_len, channels, height, width] to [batch_size*seq_len, channels, height, width]
        x = x.view(batch_size * seq_len, channels, height, width)

        features = self.cnn(x)

        # Reshape back to [batch_size, seq_len, -1]
        features = features.view(batch_size, seq_len, -1)

        if hidden is None:
            hidden = self.init_hidden(batch_size, x.device)

        lstm_out, hidden = self.lstm(features, hidden)

        poses = self.regressor(lstm_out)

        return poses, hidden


class OpticalFlowCNNBackbone(nn.Module):
    def __init__(
        self,
        in_channels: int = 2,
        input_res: tuple[int, int] = (192, 640),
        dropout: float = 0.0,
    ) -> None:
        super(OpticalFlowCNNBackbone, self).__init__()

        def conv_block(
            in_channels: int,
            out_channels: int,
            kernel_size: int = 3,
            stride: int = 1,
            padding: int = 1,
            dropout: float = 0.0,
            relu: bool = True,
            with_pool: bool = True,
        ) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
                nn.ReLU(inplace=True) if relu else nn.Identity(),
                nn.Dropout2d(p=dropout),
                nn.MaxPool2d(kernel_size=3, stride=2) if with_pool else nn.Identity(),
            )

        self.features = nn.Sequential(
            conv_block(in_channels, 16, dropout=dropout, with_pool=True),
            conv_block(16, 32, dropout=dropout, with_pool=True),
            conv_block(32, 64, dropout=dropout, with_pool=True),
            conv_block(64, 128, dropout=dropout, with_pool=True),
            conv_block(128, 128, dropout=dropout, with_pool=True),
            conv_block(128, 256, dropout=dropout, with_pool=True),
            conv_block(256, 256, dropout=dropout, with_pool=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class DeepVOF_2(nn.Module):
    def __init__(
        self,
        in_channels: int = 2,
        input_res: tuple[int, int] = (192, 640),
        hidden_size: int = 128,
        lstm_layers: int = 2,
        pose_dim: int = 6,
        conv_dropout: float = 0.0,
        lstm_dropout: float = 0.0,
    ) -> None:
        super(DeepVOF_2, self).__init__()

        self.cnn = OpticalFlowCNNBackbone(in_channels, input_res, conv_dropout)

        # compute cnn feature dim dynamically by forwarding a dummy tensor
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, *input_res)
            out = self.cnn(dummy)
            # exclude batch dimension
            self.cnn_feature_dim = int(out.view(1, -1).size(1))

        self.lstm = nn.LSTM(
            input_size=self.cnn_feature_dim,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout if lstm_layers > 1 else 0.0,
        )

        # self.regressor = nn.Linear(2 * hidden_size, pose_dim)
        self.regressor = nn.Linear(self.cnn_feature_dim, pose_dim)

    def init_hidden(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.zeros(
            self.lstm.num_layers * 2, batch_size, self.lstm.hidden_size, device=device
        )
        c = torch.zeros(
            self.lstm.num_layers * 2, batch_size, self.lstm.hidden_size, device=device
        )
        return (h, c)

    def forward(
        self, x: torch.Tensor, hidden: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch_size, seq_len, channels, height, width = x.shape

        x = x.view(batch_size * seq_len, channels, height, width)

        features = self.cnn(x)

        features = features.view(batch_size, seq_len, -1)

        # if hidden is None:
        #     hidden = self.init_hidden(batch_size, x.device)

        # lstm_out, hidden = self.lstm(features, hidden)

        # poses = self.regressor(lstm_out)
        poses = self.regressor(features)

        return poses, hidden


def load_pretrained_flownet(model: nn.Module, flownet_path: str) -> nn.Module:
    flownet_checkpoint = torch.load(flownet_path, weights_only=True)
    flownet_state_dict = flownet_checkpoint["state_dict"]

    deepvo_state_dict = model.state_dict()

    mapping = {
        "conv1.0": "cnn.features.0.0",
        "conv2.0": "cnn.features.1.0",
        "conv3.0": "cnn.features.2.0",
        "conv3_1.0": "cnn.features.3.0",
        "conv4.0": "cnn.features.4.0",
        "conv4_1.0": "cnn.features.5.0",
        "conv5.0": "cnn.features.6.0",
        "conv5_1.0": "cnn.features.7.0",
        "conv6.0": "cnn.features.8.0",
    }

    for flownet_layer, deepvo_layer in mapping.items():
        if flownet_layer + ".weight" in flownet_state_dict:
            deepvo_state_dict[deepvo_layer + ".weight"] = flownet_state_dict[
                flownet_layer + ".weight"
            ]
        if flownet_layer + ".bias" in flownet_state_dict:
            deepvo_state_dict[deepvo_layer + ".bias"] = flownet_state_dict[
                flownet_layer + ".bias"
            ]

    # # Load updated state_dict into DeepVOF_1 model
    model.load_state_dict(deepvo_state_dict, strict=False)
    print("Successfully loaded FlowNet encoder weights into DeepVOF_1.")

    return model


class PoseLoss(nn.Module):
    def __init__(self) -> None:
        super(PoseLoss, self).__init__()

        # self.t_weight = nn.Parameter(torch.zeros(1))
        # self.r_weight = nn.Parameter(torch.zeros(1))

        # self.__warned_this_epoch = False

        self.rot_weight = 100.0

    # def reset_epoch_warning(self):
    #     self.__warned_this_epoch = False

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        t_pred, r_pred = pred[..., :3], pred[..., 3:]
        t_target, r_target = target[..., :3], target[..., 3:]

        t_loss = torch.mean((t_pred - t_target) ** 2)
        r_loss = torch.mean((r_pred - r_target) ** 2)

        # self.t_weight.data.clamp_(-1.0, 1.0)
        # self.r_weight.data.clamp_(-1.0, 1.0)

        # if not self.__warned_this_epoch:
        #     if abs(self.t_weight.item()) == 1.0:
        #         tqdm.write(
        #             f"[PoseLoss] WARNING: t_weight hit clamp boundary ({self.t_weight.item():.4f})"
        #         )
        #         self.__warned_this_epoch = True
        #     if abs(self.r_weight.item()) == 1.0:
        #         tqdm.write(
        #             f"[PoseLoss] WARNING: r_weight hit clamp boundary ({self.r_weight.item():.4f})"
        #         )
        #         self.__warned_this_epoch = True

        # # exp(-s) * MSE + log(1 + exp(2s)) form keeps loss non-negative
        # total = (
        #     torch.exp(-self.t_weight) * t_loss
        #     + torch.log1p(torch.exp(2 * self.t_weight)) / 2
        #     + torch.exp(-self.r_weight) * r_loss
        #     + torch.log1p(torch.exp(2 * self.r_weight)) / 2
        # )

        total = t_loss + self.rot_weight * r_loss

        return total
