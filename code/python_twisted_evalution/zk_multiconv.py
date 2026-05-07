import numpy as np
from typing import List, Tuple, Dict

import pdb

class MultiChannelConvProtocol:
    """
    模拟Protocol 2: zk-MultiConv
    用于证明多通道卷积
    """
    
    def __init__(self, field_size: int = 2**31 - 1, seed: int = 42):
        self.field_size = field_size
        self.rng = np.random.RandomState(seed)
        
    def random_field_element(self) -> int:
        return self.rng.randint(0, self.field_size)
    
    def pad_to_power_of_two(self, n: int) -> int:
        """填充到最近的2的幂"""
        return 1 << (n - 1).bit_length()
    
    def multilinear_extension(self, tensor: Dict, indices: Tuple) -> int:
        """
        简化的多线性扩展计算
        tensor: 存储张量值的字典
        indices: 索引元组
        """
        # 简化的MLE计算，实际使用多项式承诺
        key = tuple(indices)
        return tensor.get(key, 0) % self.field_size
    
    def twisted_evaluation(self, tensor: Dict, prefix: Tuple, β: int, length: int) -> int:
        """
        扭曲评估：∑_{i=0}^{length-1} tensor(prefix||bin(i)) * β^i
        """
        result = 0
        β_power = 1
        
        for i in range(length):
            key = prefix + (i,)
            if key in tensor:
                result = (result + tensor[key] * β_power) % self.field_size
            β_power = (β_power * β) % self.field_size
            
        return result
    
    def simulate_2d_to_1d_conversion(self, X_2d: np.ndarray, W_2d: np.ndarray) -> Tuple:
        """
        模拟2D卷积到1D卷积的转换（如论文第4.3节）
        """
        n, _ = X_2d.shape
        m, _ = W_2d.shape
        
        # 将2D输入展平为1D
        X_1d = X_2d.flatten()
        
        # 创建填充的核（论文中的转换）
        K = n * m
        W_padded = np.zeros(K, dtype=int)
        
        # 按论文公式填充
        for t in range(m):
            for l in range(m):
                idx = (m-1-t) * n + (n-1-l)
                if idx < K:
                    W_padded[idx] = W_2d[t, l]
        
        return X_1d, W_padded, K
    
    def run_protocol(self, C: int, D: int, n: int, m: int):
        """
        运行Protocol 2的核心逻辑
        """
        print("=" * 60)
        print(f"Protocol 2: zk-MultiConv 模拟")
        print(f"C={C}输入通道, D={D}输出通道, n={n}输入大小, m={m}核大小")
        print("=" * 60)
        
        # 1. 参数设置
        C_pad = self.pad_to_power_of_two(C)
        D_pad = self.pad_to_power_of_two(D)
        n_pad = self.pad_to_power_of_two(n)
        
        N = n_pad * n_pad  # n^2
        K = n_pad * m      # n * m
        
        print(f"填充后: C={C_pad}, D={D_pad}, n={n_pad}")
        print(f"N = n^2 = {N}, K = n*m = {K}")
        
        # 2. 模拟数据（多通道卷积的输入）
        # 简化的数据生成
        X_tensor = {}  # 存储 X(c, i, j)
        W_tensor = {}  # 存储 W(c, d, t, l)
        Y_tensor = {}  # 存储 Y(d, j, k)
        
        # 生成随机数据
        print("\n1. 生成模拟数据...")
        for c in range(C_pad):
            for i in range(N):
                X_tensor[(c, i)] = self.random_field_element()
                
        for c in range(C_pad):
            for d in range(D_pad):
                for t in range(m):
                    for l in range(m):
                        W_tensor[(c, d, t, l)] = self.random_field_element()
                        
        # 3. 验证者发送随机挑战
        print("\n2. 验证者发送随机挑战...")
        β = self.random_field_element()          # 用于扭曲评估
        r_D = tuple(self.random_field_element() % 2 for _ in range(D_pad.bit_length()))
        
        print(f"随机挑战 β = {β}")
        print(f"随机组合向量 r_D = {r_D}")
        
        # 4. 证明者计算 S_XW
        print("\n3. 证明者计算 S_XW...")
        
        # 计算组合后的核 W'(c)
        W_prime = {}
        for c in range(C_pad):
            # α_d = eq(r_D, bin(d)) 的简化
            W_prime_sum = 0
            for d in range(D_pad):
                # 简化的eq计算
                α_d = 1  # 实际应根据r_D和d计算
                for t in range(m):
                    for l in range(m):
                        key = (c, d, t, l)
                        if key in W_tensor:
                            W_prime_sum = (W_prime_sum + α_d * W_tensor[key]) % self.field_size
            W_prime[(c,)] = W_prime_sum
        
        # 计算 S_XW = ∑_c X'(c) * W''(c)
        S_XW = 0
        for c in range(C_pad):
            # X'(c) = ∑_i X(c,i) * β^i
            X_prime = self.twisted_evaluation(X_tensor, (c,), β, N)
            
            # W''(c) = ∑_j W(c, r_D, j) * β^j
            # 简化：使用组合后的核
            W_double_prime = self.twisted_evaluation(W_prime, (c,), β, K)
            
            S_XW = (S_XW + X_prime * W_double_prime) % self.field_size
        
        print(f"计算出的 S_XW = {S_XW}")
        
        # 5. 运行Sumcheck协议（简化版本）
        print("\n4. 运行Sumcheck协议...")
        
        # 随机点 r_C
        r_C = tuple(self.random_field_element() % 2 for _ in range(C_pad.bit_length()))
        print(f"Sumcheck生成的随机点 r_C = {r_C}")
        
        # 6. 证明扭曲评估（Protocol 1的调用）
        print("\n5. 证明扭曲评估关系...")
        
        # (a) 证明 X'(r_C)
        print("(a) 证明 X'(r_C):")
        X_prime_at_rC = self.twisted_evaluation(X_tensor, r_C, β, N)
        print(f"  X'(r_C) = {X_prime_at_rC}")
        
        # (b) 证明 W''(r_C)
        print("(b) 证明 W''(r_C):")
        # 需要构建 W(c, r_D, j) 的张量
        W_rD_tensor = {}
        for c in range(C_pad):
            for j in range(K):
                # 简化：假设有相应的值
                key = (c,) + r_D + (j,)
                W_rD_tensor[key] = self.random_field_element()
                
        W_double_prime_at_rC = self.twisted_evaluation(W_rD_tensor, r_C + r_D, β, K)
        print(f"  W''(r_C) = {W_double_prime_at_rC}")
        
        # 7. 验证输出一致性
        print("\n6. 验证输出一致性...")
        
        # 计算扭曲评估的输出
        Y_eval = 0
        for i in range(N + K - 1):
            # 简化的Y值获取
            key = r_D + (i,)
            if key in Y_tensor:
                β_power = pow(β, i, self.field_size)
                Y_eval = (Y_eval + Y_tensor[key] * β_power) % self.field_size
        
        print(f"扭曲评估的输出 ∑_i Y(r_D, i) * β^i = {Y_eval}")
        print(f"需要验证: S_XW == Y_eval")
        
        # 8. 验证结果
        if S_XW == Y_eval:
            print("\n✅ Protocol 2 验证通过！")
            print("多通道卷积关系得到证明")
            return True
        else:
            print("\n❌ Protocol 2 验证失败")
            return False
    
    def demonstrate_optimization(self):
        """
        演示随机线性组合的优化效果
        """
        print("\n" + "=" * 60)
        print("随机线性组合优化演示")
        print("=" * 60)
        
        # 原始方法：需要证明 C×D 个卷积
        C, D = 16, 32
        n, m = 64, 4
        
        print(f"原始情况: C={C}, D={D}")
        print(f"需要证明 {C}×{D} = {C*D} 个独立的卷积")
        
        # Protocol 2 的方法
        print(f"\nProtocol 2 的方法:")
        print("1. 验证者选择随机组合向量 r_D")
        print("2. 将所有 D 个输出通道线性组合")
        print("3. 核也被相应组合: W'_c = ∑_d α_d · W_{c,d}")
        print(f"4. 现在只需要证明 {C} 个卷积（而不是 {C*D} 个）")
        
        # 复杂度对比
        print(f"\n复杂度对比:")
        print(f"zkCNN [9]: O(CDn²) = O({C}×{D}×{n}²) ≈ O({C*D*n*n:,})")
        print(f"Protocol 2: O((C+D)n² + CDm²)")
        print(f"          = O(({C}+{D})×{n}² + {C}×{D}×{m}²)")
        print(f"          = O({C+D}×{n*n} + {C*D*m*m})")
        print(f"          ≈ O({(C+D)*n*n:,} + {C*D*m*m:,})")
        
        reduction_factor = (C*D*n*n) / ((C+D)*n*n + C*D*m*m)
        print(f"\n优化倍数: ≈ {reduction_factor:.1f}倍")


def main():
    """主函数演示Protocol 2"""
    protocol = MultiChannelConvProtocol(field_size=1000003, seed=123)
    
    # 运行Protocol 2演示
    print("CNN-Verf论文 Protocol 2 (zk-MultiConv) 模拟")
    print("=" * 60)
    
    # 测试小规模例子
    success = protocol.run_protocol(
        C=2,    # 输入通道数
        D=3,    # 输出通道数  
        n=4,    # 输入大小
        m=2     # 核大小
    )
    
    # 演示优化效果
    protocol.demonstrate_optimization()
    
    # 解释Protocol 2的关键步骤
    print("\n" + "=" * 60)
    print("Protocol 2 关键步骤总结")
    print("=" * 60)
    print("""
    1. 2D卷积转换为1D卷积
       - 输入: X ∈ F^{C×n×n} → 展平为 X ∈ F^{C×N}, N=n²
       - 核: W ∈ F^{C×D×m×m} → 填充为 W ∈ F^{C×D×K}, K=n·m
    
    2. 随机线性组合输出通道
       - 验证者发送 r_D ∈ F^{log D}
       - 组合系数: α_d = eq(r_D, bin(d))
       - 将 D 个输出组合为 1 个: Y' = ∑_d α_d Y_d
    
    3. 核的相应组合
       - W'_c = ∑_d α_d W_{c,d}
       - 问题简化为: ∑_c X_c * W'_c = Y'
    
    4. 使用扭曲评估和Sumcheck证明
       - 证明 ∑_c X'(c) · W''(c) = S_XW
       - 其中 X'(c) = ∑_i X(c,i) β^i
       - W''(c) = ∑_j W(c, r_D, j) β^j
    
    5. 验证输出一致性
       - 证明 S_XW = ∑_i Y(r_D, i) β^i
    """)
    
    print("\n这个协议实现了最优的 O((C+D)n² + CDm²) 复杂度，")
    print("相比zkCNN的 O(CDn²) 有显著提升。")


if __name__ == "__main__":
    main()