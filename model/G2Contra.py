import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_dct import dct, idct

class Diffusion(nn.Module):
    def __init__(
        self,
        time_steps: int,
        device: torch.device,
        scheduler: str = "cosine",
    ):
        super(Diffusion, self).__init__()
        self.device = device
        self.time_steps = time_steps  # default 1000

        if scheduler == "cosine":
            self.betas = self._cosine_beta_schedule().to(self.device)
        elif scheduler == "linear":
            self.betas = self._linear_beta_schedule().to(self.device)
        else:
            raise ValueError(f"Invalid scheduler: {scheduler=}")

        self.alpha = 1 - self.betas
        self.gamma = torch.cumprod(self.alpha, dim=0).to(self.device)

    def _cosine_beta_schedule(self, s=0.008):
        steps = self.time_steps + 1
        x = torch.linspace(0, self.time_steps, steps)
        alphas_cumprod = (
            torch.cos(((x / self.time_steps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        )
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0, 0.999)

    def _linear_beta_schedule(self, beta_start=1e-4, beta_end=0.02):
        betas = torch.linspace(beta_start, beta_end, self.time_steps)
        return betas

    def sample_time_steps(self, shape):
        return torch.randint(0, self.time_steps, shape, device=self.device)

    def noise(self, x, t):
        noise = torch.randn_like(x)
        gamma_t = self.gamma[t].unsqueeze(-1)  # [batch_size * num_features, seq_len, 1]
        # x_t = sqrt(gamma_t) * x + sqrt(1 - gamma_t) * noise
        noisy_x = torch.sqrt(gamma_t) * x + torch.sqrt(1 - gamma_t) * noise
        return noisy_x, noise

    def forward(self, x):
        # x: [batch_size * num_features, seq_len, patch_len]
        t = self.sample_time_steps(x.shape[:2])  # [batch_size * num_features, seq_len]
        noisy_x, noise = self.noise(x, t)
        return noisy_x, noise, t
class GatedHistoryEncoder(nn.Module):
    def __init__(self, seq_len, d_model, dropout=0.1):
        super().__init__()
        # L -> D (Feature Construction)
        self.proj = nn.Linear(seq_len, d_model)

        # Information Filtering
        self.feature_conv = nn.Conv1d(d_model, d_model * 2, kernel_size=3, padding=1)

        self.glu = nn.GLU(dim=1)  # (2D -> D)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_enc):
        """
        x_enc: [B, L, N]
        """
        B, L, N = x_enc.shape

        # [B, L, N] -> [B, N, L] -> [B, N, D]
        x = self.proj(x_enc.permute(0, 2, 1))

        # [B, N, D] -> [B*N, D, 1]
        x_in = x.reshape(B * N, -1).unsqueeze(-1)

        # Conv: [B*N, 2D, 1] -> GLU -> [B*N, D, 1]
        # GLU: Out = A * Sigmoid(B)
        x_gate = self.glu(self.feature_conv(x_in))

        x_gate = x_gate.squeeze(-1).view(B, N, -1)  # [B, N, D]

        out = self.norm(x + self.dropout(x_gate))

        return out

class SpectralPriorRefiner(nn.Module):
    def __init__(self, sundial_len, d_model):
        super().__init__()
        self.proj = nn.Linear(sundial_len, d_model)

        self.freq_filter = nn.Parameter(torch.randn(1, 1, d_model // 2 + 1, 2) * 0.02)

        self.norm = nn.LayerNorm(d_model)

    def forward(self, x_sundial):
        """
        x_sundial: [B, N, SP]
        """
        x = self.proj(x_sundial)  # [B, N, SP] -> [B, N, D]

        x_f = torch.fft.rfft(x, dim=-1, norm='ortho')  # [B, N, D//2 + 1] (Complex)

        weight = torch.view_as_complex(self.freq_filter)
        x_f_filtered = x_f * weight

        x_refined = torch.fft.irfft(x_f_filtered, n=x.shape[-1], dim=-1, norm='ortho')

        out = self.norm(x + x_refined)
        return out

class BidirectionalAffinityFusion(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super().__init__()

        self.affinity_mat = nn.Linear(d_model, d_model)

        self.gate_h = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
        self.gate_s = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())

        self.out_proj = nn.Linear(d_model * 2, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h_enc, h_sun):
        """
        h_enc: [B, N, D] (History Features)
        h_sun: [B, N, D] (Sundial Features)
        """
        # [B, N, D]
        interaction = torch.tanh(self.affinity_mat(h_enc)) * h_sun

        cat_feat = torch.cat([h_enc, h_sun], dim=-1)  # [B, N, 2D]

        g_h = self.gate_h(cat_feat)  # history 的置信度
        g_s = self.gate_s(cat_feat)  # Sundial 的置信度

        h_fused = (h_enc * g_h) + (h_sun * g_s) + interaction

        cat_final = torch.cat([h_fused, h_enc], dim=-1)
        out = self.out_proj(cat_final)

        return self.dropout(out)

class DualStreamVariateNetwork(nn.Module):  # todo 1203
    def __init__(self, seq_len, sundial_len, d_model, dropout=0.1):
        super().__init__()
        # stream 1: history
        self.history_encoder = GatedHistoryEncoder(seq_len, d_model, dropout)
        # stream 2: Sundial
        self.prior_refiner = SpectralPriorRefiner(sundial_len, d_model)
        # fusion
        self.fusion_layer = BidirectionalAffinityFusion(d_model, dropout)

    def forward(self, x_enc, x_sundial):
        """
        x_enc: [B, L, N]
        x_sundial: [B, N, SP]
        """
        # Independent Learning
        h_enc = self.history_encoder(x_enc)  # [B, N, D]
        # h_sun: [B, N, D]
        h_sun = self.prior_refiner(x_sundial)  # [B, N, D]
        # Interactive Fusion
        h_out = self.fusion_layer(h_enc, h_sun)  # [B, N, D]

        return h_out

class GatedFusion(nn.Module):
    def __init__(self, L, D):
        super().__init__()
        self.enc_proj = nn.Linear(L, D)
        self.gate_proj = nn.Linear(D, D)

    def forward(self, x_enc, x_sundial, x_retrieved):
        """
        x_enc:        [B, L, N]
        x_sundial:    [B, D, N]
        x_retrieved:  [B, D, N]
        """

        # [B, L, N] -> [B, N, L]
        x_enc = x_enc.permute(0, 2, 1)

        # [B, N, L] -> [B, N, D]
        x_enc_proj = self.enc_proj(x_enc)

        # gate: [B, N, D]
        gate = torch.sigmoid(self.gate_proj(x_enc_proj))

        # [B, N, D]
        x_sundial = x_sundial.permute(0, 2, 1)
        x_retrieved = x_retrieved.permute(0, 2, 1)

        # gated fusion
        x_fused = (
            x_enc_proj
            + gate * x_sundial
            + (1.0 - gate) * x_retrieved
        )

        # [B, N, D] -> [B, D, N]
        return x_fused.permute(0, 2, 1)

class GraphLearner(nn.Module):
    def __init__(self, enc_in, nd, d_model):
        super().__init__()
        self.enc_in = enc_in
        self.nd = nd
        self.nodeEmbedding_1 = nn.Parameter(torch.randn(self.enc_in, self.nd))
        self.nodeEmbedding_2 = nn.Parameter(torch.randn(self.nd, self.enc_in))
        self.nodeEmb_gate1 = nn.Sequential(nn.Linear(d_model + self.nd, 1), nn.Tanh(), nn.ReLU())
        self.nodeEmb_gate2 = nn.Sequential(nn.Linear(d_model + self.nd, 1), nn.Tanh(), nn.ReLU())
        self.nodeLinear1 = nn.Linear(d_model, self.nd)
        self.nodeLinear2 = nn.Linear(d_model, self.nd)
    def forward(self, x):
        B, _, _ = x.shape
        nodeEmb_1 = self.nodeEmbedding_1.view(1, self.enc_in, self.nd).repeat(B, 1, 1)  # [B,N,nd]
        nodeEmb_2 = self.nodeEmbedding_2.view(1, self.nd, self.enc_in).repeat(B, 1, 1)
        nodeGate_1 = self.nodeEmb_gate1(torch.cat([x, nodeEmb_1], dim=-1))  # [B,N,D+nd] -> # [B,N,1]
        nodeGate_2 = self.nodeEmb_gate2(torch.cat([x, nodeEmb_2.permute(0, 2, 1)], dim=-1))
        xL1 = nodeGate_1 * self.nodeLinear1(x)  # [B,N,nd]
        xL2 = nodeGate_2 * self.nodeLinear2(x)
        nodevector_1 = nodeEmb_1 + xL1
        nodevector_2 = nodeEmb_2 + xL2.permute(0, 2, 1)
        adj = F.softmax(F.relu(torch.matmul(nodevector_1, nodevector_2)), dim=-1)
        return adj

class CorrelationGraphGuidedBlock(nn.Module):
    def __init__(self, configs, n_heads=8, dropout=0.1):
        super().__init__()

        self.enc_in = configs.enc_in
        self.nd = configs.nodedim
        d_model = configs.d_model

        # self-attention
        # self.norm_attn = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads,
                                               dropout=dropout, batch_first=True)

        # self.norm_graph = nn.LayerNorm(d_model)
        self.graph_learner_curr = GraphLearner(self.enc_in, self.nd, d_model)
        self.graph_learner_ret = GraphLearner(self.enc_in, self.nd, d_model)

        # [B, 2, N, N] -> [B, 1, N, N]
        self.adj_fusion = nn.Sequential(
            nn.Conv2d(2, configs.adj_channel, kernel_size=1),  # 1x1 conv across channels
            nn.ReLU(),
            nn.Conv2d(configs.adj_channel, 1, kernel_size=1),
            nn.Sigmoid()
        )

        self.gcn_proj = nn.Linear(d_model, d_model)

        # output projection: [B, N, 2*D] -> [B, N, D]
        self.out_proj = nn.Linear(d_model * 2, d_model)
        self.dropout = nn.Dropout(configs.inner_dropout)

    def forward(self, x_curr, x_retrieved):
        """
        args:
            x_curr: [B, D, N]
            x_retrieved: [B, D, N]
        returns:
            out: [B, D, N]
            aux_loss: scalar
        """
        B, D, N = x_curr.shape

        h = x_curr.permute(0, 2, 1)  # [B, N, D]
        r = x_retrieved.permute(0, 2, 1)  # [B, N, D]

        # self-attention
        h_norm = h # self.norm_attn(h)
        attn_out, _ = self.self_attn(h_norm, h_norm, h_norm)  # [B, N, D]

        # adjacency matrices
        adj_h = self.graph_learner_curr(h)
        adj_r = self.graph_learner_ret(r)

        # [B, 2, N, N]
        adj_stack = torch.stack([adj_h, adj_r], dim=1)

        # alpha (Learnable gating based on structure)
        alpha = self.adj_fusion(adj_stack).squeeze(1)  # [B, N, N]
        adj_final = alpha * adj_h + (1 - alpha) * adj_r  # [B, N, N]

        # GCN operation
        gcn_out = torch.einsum('brn,bnv->brv', (h.permute(0,2,1), adj_final))
        gcn_out = self.gcn_proj(gcn_out.permute(0, 2, 1))

        # concatenate branches: [B, N, D] cat [B, N, D] -> [B, N, 2D]
        combined = torch.cat([attn_out, gcn_out], dim=-1)
        out = self.out_proj(combined)
        out = self.dropout(out)

        # residual connection
        out = h + out

        # auxiliary loss (structure_loss)
        loss_structure = F.mse_loss(adj_h, adj_r.detach())

        out = out.permute(0, 2, 1)  # [B, D, N]

        return out, loss_structure

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.sundial_pred_len = configs.sundial_pred_len
        self.output_attention = configs.output_attention
        self.use_norm = configs.use_norm
        self.fusion_layer_num = configs.fusion_layer_num
        self.enc_in = configs.enc_in
        self.d_model = configs.d_model
        self.device = self._acquire_device(configs)

        self.dual_stream_net = DualStreamVariateNetwork(
            seq_len=configs.seq_len,
            sundial_len=configs.sundial_pred_len,
            d_model=configs.d_model,
            dropout=configs.dropout
        )

        self.diffusion = Diffusion(
            time_steps=configs.time_steps,
            device=self.device,
            scheduler=configs.scheduler,
        )

        self.retrieved_linear = nn.Linear(configs.seq_len + configs.pred_len,configs.d_model)

        self.layers = nn.ModuleList([
            CorrelationGraphGuidedBlock(configs)
            for _ in range(configs.fusion_layer_num)
        ])

        self.predict_projector = nn.Linear(configs.d_model, self.pred_len)
        self.dropout = nn.Dropout(p=configs.inner_dropout)

    def _acquire_device(self, configs):
        if configs.use_gpu and torch.cuda.is_available():
            if configs.use_multi_gpu:
                device = torch.device(f'cuda:{configs.gpu}')
            else:
                device = torch.device(f'cuda:{configs.gpu}')
        else:
            device = torch.device('cpu')

        return device

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec, x_retrieved, x_sundial):
        """
        x_enc: [Batch, Seq_Len, Vars]
        x_retrieved: [Batch, Top_k, Seq_Len + Pred_Len, Vars]
        """
        # RevIN Normalization
        means = None
        stdev = None
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

            if x_retrieved is not None:
                # x_retrieved shape: [B, k, L+P, N]
                # ret_history = x_retrieved[:, :, :self.seq_len, :]
                # means_ret = ret_history.mean(2, keepdim=True).detach()
                # stdev_ret = torch.sqrt(torch.var(ret_history, dim=2, keepdim=True, unbiased=False) + 1e-5)
                # x_retrieved = (x_retrieved - means_ret) / stdev_ret

                means_expand = means.unsqueeze(1)
                stdev_expand = stdev.unsqueeze(1)
                x_retrieved = (x_retrieved - means_expand) / stdev_expand

        # B: Batch, L: Seq_Len, N: Variables (Channels)
        B, L, N = x_enc.shape
        # with torch.no_grad():
        #     sundial_output_flat = self.sundial.generate(
        #         inputs=sundial_input,
        #         max_new_tokens=self.sundial_pred_len,
        #         num_samples=1,
        #         revin=False
        #     )
        #
        #     if sundial_output_flat.shape[2] > self.sundial_pred_len:
        #         sundial_pred_flat = sundial_output_flat[:,:, -self.sundial_pred_len:]
        #     else:
        #         sundial_pred_flat = sundial_output_flat

        # output_sundial = x_sundial.permute(0, 2, 1)

        x_sundial_fusion = self.dual_stream_net(x_enc, x_sundial).permute(0, 2, 1)  # ->[B,D,N]

        if x_retrieved is not None:  # x_retrieved: [B, k, L+P, N]
            x_retrieved = x_retrieved.reshape(-1,self.enc_in,self.seq_len+self.pred_len) # [B*k,N,L+P]
            retrieved_history = x_retrieved[:, :, :self.seq_len]
            retrieved_future = x_retrieved[:, :, -self.pred_len:]
            noise_retrieved_future, noise, t = self.diffusion(retrieved_future)  # [batch_size * num_features, seq_len, patch_len]
            noise_retrieved_all = torch.cat((retrieved_history,noise_retrieved_future),dim=2)  # [B*k,N,L+P]
            output_retrieved = torch.mean(self.retrieved_linear(noise_retrieved_all).reshape(B,-1,self.enc_in,self.d_model),dim=1).permute(0,2,1) # [B*k,N,D]->[B,D,N]

            # x_retrieved = x_retrieved.reshape(-1,self.enc_in,self.seq_len+self.pred_len) # [B*k,N,L+P]
            # noise_retrieved, noise, t = self.diffusion(x_retrieved)  # [batch_size * num_features, seq_len, patch_len]
            # output_retrieved = torch.mean(self.retrieved_linear(noise_retrieved).reshape(B,-1,self.enc_in,self.d_model),dim=1).permute(0,2,1) # [B,N,D]

            # x_retrieved = x_retrieved.reshape(-1,self.enc_in,self.seq_len+self.pred_len) # [B*k,N,L+P]
            # output_retrieved = torch.mean(self.retrieved_linear(x_retrieved).reshape(B,-1,self.enc_in,self.d_model),dim=1).permute(0,2,1) # [B*k,N,D]

        current_state = x_sundial_fusion
        total_aux_loss = 0
        for layer in self.layers:  # retrieved 信息被逐层注入以校准 graph
            current_state, aux_loss = layer(current_state, output_retrieved)
            total_aux_loss += aux_loss

        dec_out = current_state
        dec_out = self.predict_projector(dec_out.permute(0, 2, 1)).permute(0, 2, 1)

        if self.use_norm:
            dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        return dec_out, None, total_aux_loss

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, x_retrieved, x_sundial, mask=None):
        dec_out, attns, total_aux_loss = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec, x_retrieved, x_sundial)

        if self.output_attention:
            return dec_out[:, -self.pred_len:, :], attns
        else:
            return dec_out[:, -self.pred_len:, :], total_aux_loss  # [B, L, D]