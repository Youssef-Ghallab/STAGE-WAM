"""Speed fix for the Qwen3.x vision tower: its patch embedding as a linear layer (same weights, same outputs)."""




def patch_embed_as_linear(self, hidden_states):
    """Qwen3_5VisionPatchEmbed.forward with the Conv3d (kernel == stride) written as a matrix multiply; same flatten order (C, T, P, P)."""
    import torch.nn.functional as F
    weight = self.proj.weight
    return F.linear(hidden_states.to(dtype=weight.dtype), weight.reshape(self.embed_dim, -1), self.proj.bias)
