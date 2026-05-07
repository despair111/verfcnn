import random
import hashlib
from typing import Tuple, Optional
from dataclasses import dataclass

# =============== BLS12-381 参数 ===============
class BLS12_381:
    """BLS12-381曲线参数"""
    
    # 基域Fq模数 p
    q = 0x1a0111ea397fe69a4b1ba7b6434bacd764774b84f38512bf6730d2a0f6b0f6241eabfffeb153ffffb9feffffffffaaab
    
    # 标量域Fr模数 r (阶N)
    r = 0x73eda753299d7d483339d80809a1d80553bda402fffe5bfefffffff00000001
    
    # G1生成元坐标 (仿射坐标)
    G1_x = 0x17f1d3a73197d7942695638c4fa9ac0fc3688c4f9774b905a14e3a3f171bac586c55e83ff97a1aefb3af00adb22c6bb
    G1_y = 0x08b3f481e3aaa0f1a09e30ed741d8ae4fcf5e095d5d00af600db18cb2c04b3edd03cc744a2888ae40caa232946c5e7e1
    
    # 曲线参数 b (y² = x³ + b)
    b = 4

# =============== 有限域运算 ===============
class Fq:
    """BLS12-381基域 Fq 元素"""
    
    def __init__(self, value: int):
        self.value = value % BLS12_381.q
        
    def __add__(self, other):
        if isinstance(other, Fq):
            return Fq((self.value + other.value) % BLS12_381.q)
        return Fq((self.value + other) % BLS12_381.q)
    
    def __sub__(self, other):
        if isinstance(other, Fq):
            return Fq((self.value - other.value) % BLS12_381.q)
        return Fq((self.value - other) % BLS12_381.q)
    
    def __mul__(self, other):
        if isinstance(other, Fq):
            return Fq((self.value * other.value) % BLS12_381.q)
        return Fq((self.value * other) % BLS12_381.q)
    
    def __pow__(self, exponent: int):
        return Fq(pow(self.value, exponent, BLS12_381.q))
    
    def inverse(self):
        """模逆元"""
        return Fq(pow(self.value, BLS12_381.q - 2, BLS12_381.q))
    
    def __eq__(self, other):
        if isinstance(other, Fq):
            return self.value == other.value
        return self.value == other
    
    def __neg__(self):
        return Fq(-self.value)
    
    def __repr__(self):
        return hex(self.value)
    
    def is_zero(self):
        return self.value == 0
    
    @classmethod
    def random(cls):
        """生成随机域元素"""
        return cls(random.randint(0, BLS12_381.q - 1))

# =============== 椭圆曲线点 ===============
@dataclass
class ECPoint:
    """椭圆曲线点 (仿射坐标)"""
    x: Fq
    y: Fq
    is_infinity: bool = False
    
    @classmethod
    def infinity(cls):
        """无穷远点"""
        return cls(Fq(0), Fq(0), True)
    
    @classmethod
    def generator(cls):
        """G1生成元"""
        return cls(Fq(BLS12_381.G1_x), Fq(BLS12_381.G1_y))
    
    def __add__(self, other):
        """点加法"""
        if self.is_infinity:
            return other
        if other.is_infinity:
            return self
        
        # P + (-P) = O
        if self.x == other.x and self.y == -other.y:
            return ECPoint.infinity()
        
        # 相同点：点加倍
        if self == other:
            return self.double()
        
        # 不同点：点加法
        lam = (other.y - self.y) * (other.x - self.x).inverse()
        x3 = lam * lam - self.x - other.x
        y3 = lam * (self.x - x3) - self.y
        
        return ECPoint(x3, y3)
    
    def double(self):
        """点加倍"""
        if self.is_infinity or self.y.is_zero():
            return ECPoint.infinity()
        
        lam = (Fq(3) * self.x * self.x) * (Fq(2) * self.y).inverse()
        x3 = lam * lam - Fq(2) * self.x
        y3 = lam * (self.x - x3) - self.y
        
        return ECPoint(x3, y3)
    
    def __mul__(self, scalar: int):
        """标量乘法（快速幂）"""
        if scalar == 0 or self.is_infinity:
            return ECPoint.infinity()
        
        result = ECPoint.infinity()
        point = self
        s = scalar % BLS12_381.r
        
        while s > 0:
            if s & 1:
                result = result + point
            point = point.double()
            s >>= 1
        
        return result
    
    def __rmul__(self, scalar: int):
        return self.__mul__(scalar)
    
    def __eq__(self, other):
        if self.is_infinity and other.is_infinity:
            return True
        if self.is_infinity or other.is_infinity:
            return False
        return self.x == other.x and self.y == other.y
    
    def __repr__(self):
        if self.is_infinity:
            return "ECPoint(Infinity)"
        return f"ECPoint(x={self.x}, y={self.y})"
    
    def is_on_curve(self):
        """验证点是否在曲线上"""
        if self.is_infinity:
            return True
        left = self.y * self.y
        right = self.x * self.x * self.x + Fq(BLS12_381.b)
        return left == right

# =============== 消息编码/解码 ===============
class MessageEncoder:
    """消息与曲线点之间的编码转换"""
    
    @staticmethod
    def encode_to_point(message: bytes) -> ECPoint:
        """将消息编码为曲线点（简单Koblitz编码）"""
        # 注意：实际应用需要使用更安全的编码方式（如Elligator）
        hash_int = int.from_bytes(hashlib.sha256(message).digest(), 'big')
        
        # 尝试找到曲线上的点
        for i in range(100):  # 尝试100次
            x = Fq((hash_int + i) % BLS12_381.q)
            
            # 计算 y² = x³ + b
            y_squared = x * x * x + Fq(BLS12_381.b)
            
            # 尝试开平方（在Fq中）
            y = MessageEncoder._sqrt(y_squared)
            if y is not None:
                return ECPoint(x, y)
        
        raise ValueError("无法将消息编码为曲线点")
    
    @staticmethod
    def _sqrt(value: Fq) -> Optional[Fq]:
        """在Fq中计算平方根（使用Tonelli-Shanks简化版）"""
        # 简化：q ≡ 3 mod 4 时，sqrt(a) = a^((q+1)/4)
        if BLS12_381.q % 4 == 3:
            exponent = (BLS12_381.q + 1) // 4
            root = pow(value.value, exponent, BLS12_381.q)
            if (root * root) % BLS12_381.q == value.value:
                return Fq(root)
        return None
    
    @staticmethod
    def decode_from_point(point: ECPoint) -> bytes:
        """从曲线点解码消息（简单逆Koblitz编码）"""
        if point.is_infinity:
            return b''
        
        # 简单的解码：取x坐标的最低字节部分
        x_int = point.x.value
        # 取256位（32字节），实际应根据需要调整
        return x_int.to_bytes(32, 'big')[:16]  # 取前16字节

# =============== EC-ElGamal 算法 ===============
class EC_ElGamal:
    """EC-ElGamal加密算法"""
    
    def __init__(self):
        self.G = ECPoint.generator()  # 生成元
        self.n = BLS12_381.r         # 阶
    
    def keygen(self) -> Tuple[int, ECPoint]:
        """生成密钥对"""
        # 私钥：随机标量 d ∈ [1, n-1]
        d = random.randint(1, self.n - 1)
        
        # 公钥：Q = d * G
        Q = d * self.G
        
        return d, Q
    
    def encrypt(self, Q: ECPoint, message: bytes) -> Tuple[ECPoint, ECPoint]:
        """加密消息"""
        # 1. 将消息编码为曲线点 M
        M = MessageEncoder.encode_to_point(message)
        
        # 2. 选择随机数 k ∈ [1, n-1]
        k = random.randint(1, self.n - 1)
        
        # 3. 计算密文
        # C1 = k * G
        C1 = k * self.G
        
        # C2 = M + k * Q
        C2 = M + (k * Q)
        
        return C1, C2
    
    def decrypt(self, d: int, ciphertext: Tuple[ECPoint, ECPoint]) -> bytes:
        """解密密文"""
        C1, C2 = ciphertext
        
        # 计算临时点：T = d * C1
        T = d * C1
        
        # 恢复消息点：M = C2 - T
        M = C2 + (-T)  # 相当于 C2 - T
        
        # 将点解码为消息
        return MessageEncoder.decode_from_point(M)
    
    def homomorphic_add(self, ciphertext1: Tuple[ECPoint, ECPoint], 
                        ciphertext2: Tuple[ECPoint, ECPoint]) -> Tuple[ECPoint, ECPoint]:
        """同态加法：E(m1) + E(m2) = E(m1 + m2)"""
        C1_1, C2_1 = ciphertext1
        C1_2, C2_2 = ciphertext2
        
        # 点加法
        C1_sum = C1_1 + C1_2
        C2_sum = C2_1 + C2_2
        
        return C1_sum, C2_sum

# =============== 示例和测试 ===============
def test_ec_point():
    """测试椭圆曲线点运算"""
    print("=== 测试椭圆曲线点运算 ===")
    
    G = ECPoint.generator()
    
    # 1. 验证G在曲线上
    print(f"G在曲线上: {G.is_on_curve()}")
    
    # 2. 验证G的阶
    rG = BLS12_381.r * G
    print(f"r * G 是无穷远点: {rG.is_infinity}")
    
    # 3. 测试点加法和加倍
    G2 = G + G
    G2_double = G.double()
    print(f"G + G == 2*G: {G2 == G2_double}")
    
    # 4. 测试标量乘法
    scalar = 123456
    P1 = scalar * G
    P2 = G * scalar
    print(f"标量乘法交换律: {P1 == P2}")

def test_message_encoding():
    """测试消息编码"""
    print("\n=== 测试消息编码 ===")
    
    message = b"Hello, EC-ElGamal!"
    
    # 编码为点
    point = MessageEncoder.encode_to_point(message)
    print(f"编码成功: {point.is_on_curve()}")
    
    # 解码
    decoded = MessageEncoder.decode_from_point(point)
    # 注意：解码可能不完全相同（因为编码有信息损失）
    print(f"原始消息: {message.hex()}")
    print(f"解码消息: {decoded.hex()}")

def test_ec_elgamal():
    """测试EC-ElGamal算法"""
    print("\n=== 测试EC-ElGamal算法 ===")
    
    ec_elgamal = EC_ElGamal()
    
    # 1. 生成密钥对
    d, Q = ec_elgamal.keygen()
    print(f"私钥: {hex(d)[:20]}...")
    print(f"公钥: {Q}")
    print(f"公钥在曲线上: {Q.is_on_curve()}")
    
    # 2. 加密消息
    message = b"Secret Message 123"
    print(f"\n原始消息: {message}")
    
    C1, C2 = ec_elgamal.encrypt(Q, message)
    print(f"密文C1: {C1}")
    print(f"密文C2: {C2}")
    
    # 3. 解密消息
    decrypted = ec_elgamal.decrypt(d, (C1, C2))
    print(f"解密消息: {decrypted}")
    
    # 4. 验证正确性
    if message[:len(decrypted)] == decrypted:
        print("✓ 加解密成功！")
    else:
        print("✗ 加解密失败")
        print(f"原始: {message.hex()}")
        print(f"解密: {decrypted.hex()}")
    
    return ec_elgamal, d, Q, message

def test_homomorphic():
    """测试同态性"""
    print("\n=== 测试同态加法 ===")
    
    ec_elgamal = EC_ElGamal()
    d, Q = ec_elgamal.keygen()
    
    # 两个消息
    m1 = b"Message 1"
    m2 = b"Message 2"
    
    # 分别加密
    E_m1 = ec_elgamal.encrypt(Q, m1)
    E_m2 = ec_elgamal.encrypt(Q, m2)
    
    # 同态加法
    E_sum = ec_elgamal.homomorphic_add(E_m1, E_m2)
    
    # 解密和
    decrypted_sum = ec_elgamal.decrypt(d, E_sum)
    
    # 分别解密然后相加（在点层面）
    m1_point = MessageEncoder.encode_to_point(m1)
    m2_point = MessageEncoder.encode_to_point(m2)
    expected_sum_point = m1_point + m2_point
    expected_sum = MessageEncoder.decode_from_point(expected_sum_point)
    
    print(f"消息1: {m1.hex()}")
    print(f"消息2: {m2.hex()}")
    print(f"同态解密结果: {decrypted_sum.hex()}")
    print(f"期望结果: {expected_sum.hex()}")
    
    if decrypted_sum == expected_sum:
        print("✓ 同态性验证成功！")
    else:
        print("✗ 同态性验证失败")

def benchmark():
    """性能基准测试"""
    print("\n=== 性能测试 ===")
    import time
    
    ec_elgamal = EC_ElGamal()
    
    # 生成密钥对
    start = time.time()
    d, Q = ec_elgamal.keygen()
    keygen_time = time.time() - start
    
    # 加密
    message = b"Test Message"
    start = time.time()
    C1, C2 = ec_elgamal.encrypt(Q, message)
    encrypt_time = time.time() - start
    
    # 解密
    start = time.time()
    decrypted = ec_elgamal.decrypt(d, (C1, C2))
    decrypt_time = time.time() - start
    
    print(f"密钥生成: {keygen_time:.4f}秒")
    print(f"加密: {encrypt_time:.4f}秒")
    print(f"解密: {decrypt_time:.4f}秒")
    print(f"总计: {keygen_time + encrypt_time + decrypt_time:.4f}秒")

def main():
    """主函数"""
    print("EC-ElGamal 加密算法实现 (基于BLS12-381曲线)")
    print("=" * 60)
    
    # 运行测试
    test_ec_point()
    test_message_encoding()
    
    # 测试基本加解密
    ec_elgamal, d, Q, message = test_ec_elgamal()
    
    # 测试同态性
    test_homomorphic()
    
    # 性能测试
    benchmark()
    
    print("\n" + "=" * 60)
    print("示例完成！")

# =============== 使用示例 ===============
def usage_example():
    """使用示例"""
    print("\n=== 快速使用示例 ===")
    
    # 1. 创建EC-ElGamal实例
    ec_elgamal = EC_ElGamal()
    
    # 2. Alice生成密钥对
    alice_sk, alice_pk = ec_elgamal.keygen()
    print(f"Alice公钥: {str(alice_pk)[:50]}...")
    
    # 3. Bob加密消息给Alice
    message = b"Confidential data"
    ciphertext = ec_elgamal.encrypt(alice_pk, message)
    print(f"密文生成完成")
    
    # 4. Alice解密消息
    decrypted = ec_elgamal.decrypt(alice_sk, ciphertext)
    print(f"解密结果: {decrypted}")
    
    # 5. 同态计算示例（电子投票）
    print("\n--- 电子投票示例 ---")
    
    # 投票：1表示赞成，0表示反对
    votes = [b"\x01", b"\x00", b"\x01", b"\x01"]  # 3票赞成，1票反对
    
    encrypted_votes = []
    for vote in votes:
        encrypted_votes.append(ec_elgamal.encrypt(alice_pk, vote))
    
    # 同态累加
    total = encrypted_votes[0]
    for vote in encrypted_votes[1:]:
        total = ec_elgamal.homomorphic_add(total, vote)
    
    # 解密总数
    result = ec_elgamal.decrypt(alice_sk, total)
    total_votes = int.from_bytes(result[:1], 'big')
    print(f"总票数（加密累加）: {total_votes}")
    print(f"赞成票数: {sum(int.from_bytes(v, 'big') for v in votes)}")

if __name__ == "__main__":
    main()
    usage_example()