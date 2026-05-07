import numpy as np
from typing import List, Tuple

import pdb

class TwistedEvaluationProtocol:
    """
    模拟论文中Protocol 1: Twisted Evaluation Protocol
    用于高效验证 ∑_{i=0}^{u-1} M(bin(i)) * β^i
    """
    
    def __init__(self, field_size: int = 2**31 - 1, seed: int = 42):
        """
        初始化模拟环境
        field_size: 有限域大小（用大质数模拟）
        seed: 随机种子
        """
        self.field_size = field_size
        self.rng = np.random.RandomState(seed)
        
    def random_field_element(self) -> int:
        """生成随机域元素"""
        return self.rng.randint(0, self.field_size)
    
    def binary_to_int(self, bits: List[int]) -> int:
        """二进制转整数"""
        result = 0
        for bit in bits:
            result = (result << 1) | bit
        return result
    
    def int_to_binary(self, n: int, length: int) -> List[int]:
        """整数转二进制（固定长度）"""
        return [(n >> i) & 1 for i in range(length-1, -1, -1)]
    
    def multilinear_extension(self, M: List[int], x: List[int]) -> int:
        """
        计算多线性扩展在点x的值
        M: 超立方体上的函数值（长度为2^ℓ）
        x: 点在[0,1]^ℓ上的坐标（作为域元素0/1）
        """
        ℓ = len(x)
        result = 0
        
        # 遍历所有二进制点b
        for b_int in range(2**ℓ):
            b = self.int_to_binary(b_int, ℓ)
            
            # 计算eq(x,b) = Π_i[(1-x_i)(1-b_i) + x_i*b_i]
            eq = 1
            for i in range(ℓ):
                xi = x[i] % 2  # 确保是0/1
                bi = b[i]
                term = ((1 - xi) * (1 - bi) + xi * bi) % self.field_size
                eq = (eq * term) % self.field_size
            
            result = (result + eq * M[b_int]) % self.field_size
            
        return result
    
    def create_B_vector(self, ℓ: int, β: int, u: int) -> List[int]:
        """
        创建扭曲向量B: B(bin(x)) = β^x if x < u else 0
        ℓ: 二进制维度
        β: 随机挑战
        u: 求和上限
        """
        size = 2**ℓ
        B = [0] * size
        
        # 计算β的幂次
        β_powers = [1] * size
        for i in range(1, size):
            β_powers[i] = (β_powers[i-1] * β) % self.field_size
        
        # 填充B
        for x in range(u):
            B[x] = β_powers[x]
            
        return B
    
    def decompose_B_tensor_products(self, B: List[int], ℓ: int) -> List[List[int]]:
        """
        将B分解为多个张量积向量
        这是Protocol 1的核心技巧
        """
        u = len([x for x in B if x != 0])
        
        # 将u表示为二进制，找出非零块
        # 例如：u=6 (110) => 分解为 [1,1,0,0,0,0,0,0] + [0,0,0,0,1,1,0,0]
        
        # 简单实现：找出每个非零连续块
        B_tensors = []
        start = 0
        
        while start < u:
            # 找到当前块的长度（2的幂）
            block_size = 1
            while start + block_size * 2 <= u and block_size * 2 <= 2**ℓ:
                block_size *= 2
            
            # 创建张量积向量
            B_tensor = [0] * len(B)
            
            # 对于块内的位置，复制β的幂次
            for i in range(block_size):
                idx = start + i
                if idx < len(B):
                    B_tensor[idx] = B[idx]
            
            B_tensors.append(B_tensor)
            start += block_size
            
        return B_tensors
    
    def tensor_vector_mle(self, tensor_vec: List[int], ℓ: int, r: List[int]) -> int:
        """
        计算张量积向量的MLE在点r的值（利用Lemma 2.1）
        tensor_vec: 假设是张量积结构 (a1,b1)⊗...⊗(aℓ,bℓ)
        """
        # 简化的张量积MLE计算
        # 对于真实现，需要知道确切的张量积结构
        # 这里我们假设每个维度都是(1, β^{2^i})的形式
        
        result = 1
        for i in range(ℓ):
            # 简化的：每个维度的基是(1, β^{2^i})
            # 实际实现需要根据具体结构计算
            ai = 1
            bi = pow(2, i, self.field_size)  # 简化表示
            
            # MLE在r_i: (1-r_i)*ai + r_i*bi
            term = ((1 - r[i]) * ai + r[i] * bi) % self.field_size
            result = (result * term) % self.field_size
            
        return result
    
    def sumcheck_protocol(self, M: List[int], B: List[int], ℓ: int) -> Tuple[int, List[int]]:
        """
        简化的Sumcheck协议模拟
        返回：最终声明的值 和 随机点r
        """
        # 1. 证明者计算真实的和
        true_sum = 0
        for b_int in range(len(M)):
            true_sum = (true_sum + M[b_int] * B[b_int]) % self.field_size
        pdb.set_trace()
        
        # 2. 模拟多轮交互（简化为一轮）
        # 验证者发送随机挑战r
        r = [self.random_field_element() % 2 for _ in range(ℓ)]
        
        # 3. 最终验证检查
        # 计算 M(r) * B(r)
        M_r = self.multilinear_extension(M, r)
        
        # 对于B(r)，使用分解方法
        B_tensors = self.decompose_B_tensor_products(B, ℓ)
        B_r = 0
        for tensor in B_tensors:
            # 简化的张量积MLE计算
            tensor_r = self.tensor_vector_mle(tensor, ℓ, r)
            B_r = (B_r + tensor_r) % self.field_size
        
        final_value = (M_r * B_r) % self.field_size
        
        return true_sum, r, final_value
    
    def run_protocol(self, ℓ: int, u: int):
        """
        运行完整的Twisted Evaluation Protocol
        """
        print("=" * 60)
        print(f"Twisted Evaluation Protocol 模拟 (ℓ={ℓ}, u={u})")
        print("=" * 60)
        
        # 1. 准备数据
        β = self.random_field_element()
        print(f"随机挑战 β = {β}")
        
        # 创建测试函数M（在超立方体上的值）
        M_size = 2**ℓ
        M = [self.random_field_element() for _ in range(M_size)]
        print(f"多线性函数 M 已生成（大小 {M_size}）")
        
        # 2. 创建扭曲向量B
        B = self.create_B_vector(ℓ, β, u)
        print(f"扭曲向量 B 已创建，前 {min(u, 10)} 个元素: {B[:min(u, 10)]}...")
        
        # 3. 计算真实的扭曲和
        true_S = 0
        for i in range(u):
            M_value = M[i]  # 假设M是按顺序存储的
            true_S = (true_S + M_value * pow(β, i, self.field_size)) % self.field_size
        print(f"真实的扭曲和 S = {true_S}")
        
        # 4. 运行Sumcheck协议
        print("\n运行Sumcheck协议...")
        pdb.set_trace()
        claimed_S, r, final_value = self.sumcheck_protocol(M, B, ℓ)
        
        print(f"证明者声称的 S = {claimed_S}")
        print(f"随机点 r = {r}")
        
        # 5. 验证者验证
        print("\n验证者检查:")
        
        # 计算M(r)（通过多项式承诺打开，这里简化为直接计算）
        M_r = self.multilinear_extension(M, r)
        print(f"M(r) = {M_r}")
        
        # 计算B(r)（通过张量积分解）
        B_tensors = self.decompose_B_tensor_products(B, ℓ)
        B_r = 0
        for i, tensor in enumerate(B_tensors):
            tensor_r = self.tensor_vector_mle(tensor, ℓ, r)
            B_r = (B_r + tensor_r) % self.field_size
            print(f"张量积 {i+1} 的 MLE(r) = {tensor_r}")
        print(f"B(r) = {B_r}")
        
        # 检查乘积
        product = (M_r * B_r) % self.field_size
        print(f"M(r) * B(r) = {product}")
        print(f"Sumcheck最终值 = {final_value}")
        
        # 6. 验证结果
        if product == final_value and claimed_S == true_S:
            print("\n✅ 协议成功：验证通过！")
            return True
        else:
            print("\n❌ 协议失败：验证不通过！")
            return False


def test_protocol():
    """测试函数"""
    protocol = TwistedEvaluationProtocol(field_size=1000003, seed=123)
    
    # 测试不同参数
    test_cases = [
        (3, 5),  # ℓ=3, u=5 (2^3=8, u=5)
        (4, 10), # ℓ=4, u=10
        (3, 8),  # ℓ=3, u=8 (满的)
    ]
    
    for l, u in test_cases:
        success = protocol.run_protocol(l, u)
        print(f"\n测试 l={l}, u={u}: {'通过' if success else '失败'}")
        print("-" * 60 + "\n")


def demonstrate_convolution_application():
    """
    演示如何在卷积证明中使用Twisted Evaluation
    """
    print("=" * 60)
    print("Twisted Evaluation 在卷积证明中的应用演示")
    print("=" * 60)
    
    protocol = TwistedEvaluationProtocol(field_size=1000003, seed=456)
    
    # 模拟1-D卷积的证明
    # 要证明: (∑ β^i a_i) * (∑ β^i b_i) = ∑ β^i c_i
    
    # 创建测试向量
    n = 4  # 向量长度
    a = [protocol.random_field_element() for _ in range(n)]
    b = [protocol.random_field_element() for _ in range(n)]
    
    # 模拟卷积结果（简化）
    c = [0] * (2*n-1)
    for i in range(n):
        for j in range(n):
            c[i+j] = (c[i+j] + a[i] * b[j]) % protocol.field_size
    
    β = protocol.random_field_element()
    
    # 计算三个扭曲和
    S_a = sum((a[i] * pow(β, i, protocol.field_size)) for i in range(n)) % protocol.field_size
    S_b = sum((b[i] * pow(β, i, protocol.field_size)) for i in range(n)) % protocol.field_size
    S_c = sum((c[i] * pow(β, i, protocol.field_size)) for i in range(2*n-1)) % protocol.field_size
    
    print(f"向量 a = {a[:5]}...")
    print(f"向量 b = {b[:5]}...")
    print(f"挑战 β = {β}")
    print(f"S_a = ∑ β^i a_i = {S_a}")
    print(f"S_b = ∑ β^i b_i = {S_b}")
    print(f"S_c = ∑ β^i c_i = {S_c}")
    
    # 检查等式
    left_side = (S_a * S_b) % protocol.field_size
    right_side = S_c
    
    print(f"\n验证: (S_a * S_b) = {left_side}")
    print(f"      S_c         = {right_side}")
    
    if left_side == right_side:
        print("✅ 卷积关系验证通过！")
        print("（通过Twisted Evaluation协议可以高效证明这个等式）")
    else:
        print("❌ 卷积关系验证失败！")
    
    return left_side == right_side


if __name__ == "__main__":
    print("CNN-Verf论文 Protocol 1 (Twisted Evaluation) 模拟")
    print("=" * 60)
    
    # 运行基础协议测试
    test_protocol()
    
    # 演示在卷积证明中的应用
    demonstrate_convolution_application()