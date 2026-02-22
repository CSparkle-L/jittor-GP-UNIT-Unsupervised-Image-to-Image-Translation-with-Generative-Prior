import numpy as np
import jittor as jt
import jittor.nn as nn
import faiss
import collections
# 对齐原PyTorch的OptParams命名元组（存储优化器参数）
OptParams = collections.namedtuple('OptParams', 'lr batch_size epochs decay_epochs decay_rate')
OptParams.__new__.__defaults__ = (None, None, None, None, None)
# 复现原PyTorch的_netT（线性变换网络，用于ICP的T映射）
class _netT(nn.Module):
    def __init__(self, xn, yn):
        super(_netT, self).__init__()
        self.xn = xn  # 输入维度
        self.yn = yn  # 输出维度
        # 对齐原PyTorch的网络结构：Linear→BN→ReLU→Linear→BN→ReLU→Linear
        self.lin1 = nn.Linear(xn, 128, bias=False)
        self.bn1 = nn.BatchNorm1d(128)  
        self.lin2 = nn.Linear(128, 128, bias=False)
        self.bn2 = nn.BatchNorm1d(128)
        self.lin_out = nn.Linear(128, yn, bias=False)
        self.relu = nn.ReLU()  # Jittor无inplace参数，默认等价True
    def execute(self, z):
        z = self.lin1(z)
        z = self.bn1(z)
        z = self.relu(z)
        z = self.lin2(z)
        z = self.bn2(z)
        z = self.relu(z)
        z = self.lin_out(z)
        return z

# 复现原PyTorch的_netLin（简单线性层，原代码未使用但保留完整）
class _netLin(nn.Module):
    def __init__(self, xn, yn):
        super(_netLin, self).__init__()
        self.xn = xn
        self.yn = yn
        self.lin = nn.Linear(xn, yn, bias=True)

    def execute(self, z):
        z = self.lin(z)
        return z

# 复现原PyTorch的_ICP核心类（迭代最近点训练）
# ==============================================================================
class _ICP():
    def __init__(self, e_dim, z_dim):
        self.e_dim = e_dim
        self.z_dim = z_dim
        self.netT = _netT(e_dim, z_dim)

    def train(self, z_np, opt_params):
        self.opt_params = opt_params
        for epoch in range(opt_params.epochs):
            self.train_epoch(z_np, epoch)

    def train_epoch(self, z_np, epoch):
        opt_params = self.opt_params
        batch_size = opt_params.batch_size
        n, d = z_np.shape
        batch_n = n // batch_size
        rp = np.random.permutation(n)

        # 学习率衰减（无修改）
        decay_steps = epoch // opt_params.decay_epochs
        lr = opt_params.lr * (opt_params.decay_rate ** decay_steps)

        # 初始化优化器（无修改）
        optimizerT = jt.optim.Adam(
            self.netT.parameters(),
            lr=lr,
            betas=(0.5, 0.999),
            weight_decay=1e-5
        )
        criterion = nn.MSELoss()
        self.netT.train()

        # 生成噪声与Te（无修改）
        M = batch_n * 2
        e_np = np.zeros((M * batch_size, self.e_dim), dtype=np.float32)
        Te_np = np.zeros((M * batch_size, self.z_dim), dtype=np.float32)

        for i in range(M):
            e = jt.randn(batch_size, self.e_dim)
            if jt.flags.use_cuda:
                e = e.cuda()
            y_est = self.netT.execute(e)
            e_np[i * batch_size : (i + 1) * batch_size] = e.numpy()
            Te_np[i * batch_size : (i + 1) * batch_size] = y_est.numpy()


        # FAISS近邻搜索（与原PyTorch逻辑完全一致，FAISS是独立库无需适配）
        nbrs = faiss.IndexFlatL2(self.z_dim)  # L2距离索引
        nbrs.add(Te_np.astype('float32'))  # 添加映射后的Te样本
        _, indices = nbrs.search(z_np.astype('float32'), 1)  # 为每个z找最近的Te
        indices = indices.squeeze(1)  # 压缩维度：(n,1)→(n,)

        # 开始迭代优化
        total_error = 0.0
        for i in range(batch_n):
            optimizerT.zero_grad()  # 清零梯度

            # 取当前批次的索引（对齐原PyTorch的随机打乱逻辑）
            idx_np = i * batch_size + np.arange(batch_size)
            # 从e_np中取最近邻对应的噪声（对齐原PyTorch的索引逻辑）
            e_batch = jt.array(e_np[indices[rp[idx_np]]], dtype=jt.float32)
            # 取真实的z特征（目标值）
            z_act = jt.array(z_np[rp[idx_np]], dtype=jt.float32)

            # 若使用GPU，转移到cuda
            if jt.flags.use_cuda:
                e_batch = e_batch.cuda()
                z_act = z_act.cuda()

            # 前向传播：噪声→映射得到z估计值
            z_est = self.netT.execute(e_batch)
            loss = criterion.execute(z_est, z_act)

            # 反向传播+参数更新
            optimizerT.backward(loss)  # Jittor专用反向传播接口
    

            optimizerT.step()

            # 累计损失
            total_error += loss.item()

        # 打印当前epoch的平均损失（对齐原PyTorch输出格式）
        print(f"Epoch: {epoch} Error: {total_error / batch_n:.6f}")

# ==============================================================================
# 复现原PyTorch的ICPTrainer（ICP训练器封装）
# ==============================================================================
class ICPTrainer():
    def __init__(self, f_np, d):
        """
        Args:
            f_np: 目标特征的numpy数组，shape=(n_samples, feature_dim)
            d: 随机噪声的维度（对应e_dim）
        """
        self.f_np = f_np  # 存储目标特征
        self.icp = _ICP(d, f_np.shape[1])  # 初始化ICP，z_dim=特征维度

    def train_icp(self, n_epochs):
        """对齐原PyTorch的train_icp：配置参数并启动训练"""
        # 优化器参数（完全对齐原PyTorch）
        uncca_opt_params = OptParams(
            lr=1e-3,
            batch_size=128,
            epochs=n_epochs,
            decay_epochs=50,
            decay_rate=0.5
        )
        # 启动ICP训练
        self.icp.train(self.f_np, uncca_opt_params)

# ==============================================================================
# 测试代码（验证功能完整性，与原PyTorch逻辑对齐）
# ==============================================================================
if __name__ == "__main__":
    # 环境配置（适配Jittor 1.3.0，默认使用CPU）
    jt.flags.use_cuda = False  # 若有GPU可改为True

    # 1. 模拟目标特征f_np（对应原论文中的 latent 特征）
    n_samples = 1000  # 样本数
    feature_dim = 256  # 特征维度
    f_np = np.random.randn(n_samples, feature_dim).astype(np.float32)  # 随机生成特征
    print(f"✅ 模拟目标特征：shape={f_np.shape}")

    # 2. 初始化ICPTrainer（噪声维度d=64，对齐常见设置）
    try:
        icp_trainer = ICPTrainer(f_np, d=64)
        print("✅ ICPTrainer初始化成功")
    except Exception as e:
        print(f"❌ 初始化失败: {str(e)}")
        exit(1)

    # 3. 启动ICP训练（测试10个epoch，快速验证流程）
    try:
        print("\n开始ICP训练（测试10个epoch）：")
        icp_trainer.train_icp(n_epochs=10)
        print("\n🎉 ICP训练流程验证成功！完全适配Jittor 1.3.0")
    except Exception as e:
        print(f"\n❌ 训练失败: {str(e)}")
        exit(1)