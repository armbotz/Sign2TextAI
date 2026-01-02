import torch
import torch.nn as nn
import torch.nn.functional as F

class GraphConv(nn.Module):
    """
    Spatial Graph Convolution: X_out = Sum(A_k * X * W_k)
    Input: (N, C, V, T)
    """
    def __init__(self, in_channels, out_channels, kernel_size=3):
        # kernel_size corresponds to the number of partitions in Adjacency matrix (usually 3: self, in, out)
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(in_channels, out_channels * kernel_size, kernel_size=(1, 1))

    def forward(self, x, A):
        """
        x: (N, C, V, T)
        A: (K, V, V)
        """
        N, C, V, T = x.size()
        
        # 1. 1x1 Conv to expand channels for K partitions
        # (N, C*K, V, T)
        x_k = self.conv(x)
        
        # 2. Reshape to separate K
        # (N, K, C_out, V, T)
        x_k = x_k.view(N, self.kernel_size, -1, V, T)
        
        # 3. Einstein Summation for A * X
        # A: (K, V, V) -> (k, v, w) where w is neighbor
        # x: (n, k, c, w, t)
        # out: (n, c, v, t)
        # We want to aggregate neighbors w for each vertex v using A[k, v, w]
        
        # Let's align implementation with standard ST-GCN.
        # usually: einsum('nkctv,kvw->nctw', x, A) is tricky.
        # simpler: For each k: Result += A[k] @ x[k]
        
        output = 0
        for k in range(self.kernel_size):
            # A[k]: (V, V)
            # x_k[:, k]: (N, C_out, V, T) -> permute to (N, C_out, T, V)?
            # PyTorch matmul is (..., V, V) @ (..., V, C)?
            
            # Let's do (N, C_out, T, V) @ (V, V).T ?
            # A[k] is (V_target, V_source). 
            # We want Output[v] = Sum(A[v, w] * Input[w])
            
            # x_k[:, k]: (N, C_out, V, T) -> permute to (N, C_out, T, V)?
            # We want (Batch*Channels*Time, Vertices) for MatMul with (Vertices, Vertices)
            
            curr_x = x_k[:, k, ...].clone() # (N, C_out, V, T)
            curr_x = curr_x.permute(0, 1, 3, 2).contiguous() # (N, C_out, T, V)
            curr_x = curr_x.view(N * (self.conv.out_channels // self.kernel_size) * T, V) # (N*C*T, V)
            
            # A[k]: (V, V). Transpose usually A is Adjacency so A @ X? 
            # If A[i, j] means edge j->i. 
            # Here we do X @ A.T  => (NCT, V) @ (V, V) = (NCT, V)
            
            out_k = torch.matmul(curr_x, A[k].transpose(0, 1)) 
            
            # Reshape back: (N, C, T, V) -> (N, C, V, T)
            out_k = out_k.view(N, -1, T, V).permute(0, 1, 3, 2)
            output = output + out_k
            
        return output
