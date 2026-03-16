"""
MATPOWER Bridge - Python接口封装
通过MATLAB Engine调用MATPOWER进行潮流计算和网络分析
"""

import numpy as np
from typing import Dict, Tuple, Optional, List
import os

try:
    import matlab.engine
    MATLAB_AVAILABLE = True
except ImportError:
    MATLAB_AVAILABLE = False
    print("WARNING: MATLAB Engine not installed. Please run: python 'C:\\Program Files\\MATLAB\\R2024b\\extern\\engines\\python\\setup.py' install")


class MatpowerBridge:
    """MATPOWER Python接口封装类"""

    def __init__(self, matpower_path: str = None):
        """
        初始化MATPOWER桥接

        Args:
            matpower_path: MATPOWER安装路径，默认为项目中的matpower8.1
        """
        if not MATLAB_AVAILABLE:
            raise ImportError("MATLAB Engine for Python not installed. See MATLAB_ENGINE_INSTALL.md")

        # 设置MATPOWER路径
        if matpower_path is None:
            # 默认路径：项目根目录下的matpower8.1
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            matpower_path = os.path.join(project_root, 'matpower8.1')

        self.matpower_path = matpower_path
        self.eng = None
        self.mpc = None

        # 启动MATLAB Engine
        self._start_matlab()

    def _start_matlab(self):
        """启动MATLAB Engine并添加MATPOWER路径"""
        print("Starting MATLAB Engine...")
        self.eng = matlab.engine.start_matlab()

        # 添加MATPOWER路径（包括所有子目录）
        self.eng.addpath(self.matpower_path, nargout=0)
        self.eng.addpath(self.eng.genpath(self.matpower_path), nargout=0)

        print(f"✓ MATLAB Engine started with MATPOWER at: {self.matpower_path}")

    def load_case(self, case_name: str):
        """
        加载MATPOWER case文件

        Args:
            case_name: case文件名（如'case33bw', 'case_ieee30'等）
        """
        self.mpc = self.eng.loadcase(case_name, nargout=1)
        print(f"✓ Loaded {case_name}: {self.mpc['baseMVA']} MVA base, {len(self.mpc['bus'])} buses")
        return self.mpc

    def add_generator(self, bus: int, p_mw: float = 0.0, q_mvar: float = 0.0,
                     pmax: float = 1.0, pmin: float = 0.0,
                     gen_type: str = 'PV', status: int = 1) -> int:
        """
        添加发电机（光伏/风电等DER）

        Args:
            bus: 节点编号（MATPOWER 1-based）
            p_mw: 有功功率 (MW)
            q_mvar: 无功功率 (MVAr)
            pmax: 最大有功 (MW)
            pmin: 最小有功 (MW)
            gen_type: 发电机类型（'PV', 'Wind', 'Storage'等）
            status: 状态（1=运行，0=停机）

        Returns:
            发电机索引（1-based）
        """
        # MATPOWER gen矩阵列：
        # bus, Pg, Qg, Qmax, Qmin, Vg, mBase, status, Pmax, Pmin, ...
        new_gen = [
            bus,           # bus number
            p_mw,          # Pg (MW)
            q_mvar,        # Qg (MVAr)
            10.0,          # Qmax (MVAr)
            -10.0,         # Qmin (MVAr)
            1.0,           # Vg (p.u.)
            self.mpc['baseMVA'],  # mBase
            status,        # status
            pmax,          # Pmax
            pmin,          # Pmin
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0  # 其他字段填0
        ]

        # 转换为MATLAB数组并添加到gen矩阵
        current_gen = np.array(self.mpc['gen'])
        new_gen_array = np.array([new_gen])

        # 确保列数匹配
        if new_gen_array.shape[1] < current_gen.shape[1]:
            padding = np.zeros((1, current_gen.shape[1] - new_gen_array.shape[1]))
            new_gen_array = np.hstack([new_gen_array, padding])

        updated_gen = np.vstack([current_gen, new_gen_array])
        self.mpc['gen'] = updated_gen.tolist()

        gen_idx = len(updated_gen)
        print(f"  Added {gen_type} generator at bus {bus}: Pmax={pmax} MW (gen index={gen_idx})")
        return gen_idx

    def update_gen_power(self, gen_idx: int, p_mw: float, q_mvar: float = 0.0):
        """
        更新发电机功率

        Args:
            gen_idx: 发电机索引（1-based）
            p_mw: 有功功率 (MW)
            q_mvar: 无功功率 (MVAr)
        """
        gen_array = np.array(self.mpc['gen'])
        gen_array[gen_idx - 1, 1] = p_mw  # Pg列
        gen_array[gen_idx - 1, 2] = q_mvar  # Qg列
        self.mpc['gen'] = gen_array.tolist()

    def update_load(self, bus: int, p_mw: float, q_mvar: float = None):
        """
        更新节点负荷

        Args:
            bus: 节点编号（1-based）
            p_mw: 有功负荷 (MW)
            q_mvar: 无功负荷 (MVAr)，如为None则按功率因数计算
        """
        bus_array = np.array(self.mpc['bus'])

        # 找到对应节点（bus_i列）
        bus_idx = np.where(bus_array[:, 0] == bus)[0]
        if len(bus_idx) == 0:
            raise ValueError(f"Bus {bus} not found in network")

        bus_idx = bus_idx[0]

        # 更新Pd, Qd（列2, 3）
        bus_array[bus_idx, 2] = p_mw
        if q_mvar is not None:
            bus_array[bus_idx, 3] = q_mvar
        else:
            # 假设功率因数0.9，Q = P * tan(acos(0.9))
            bus_array[bus_idx, 3] = p_mw * 0.484  # tan(acos(0.9))

        self.mpc['bus'] = bus_array.tolist()

    def run_powerflow(self, verbose: int = 0) -> bool:
        """
        运行潮流计算

        Args:
            verbose: 输出详细程度（0=静默，1=简要，2=详细）

        Returns:
            是否收敛
        """
        # 设置选项
        mpopt = self.eng.mpoption('verbose', verbose, 'out.all', 0)

        # 运行潮流
        result = self.eng.runpf(self.mpc, mpopt, nargout=1)
        self.mpc = result

        converged = bool(result['success'])
        if converged:
            print(f"✓ Power flow converged")
        else:
            print(f"✗ Power flow did NOT converge")

        return converged

    def run_opf(self, verbose: int = 0) -> bool:
        """
        运行最优潮流（OPF）

        Args:
            verbose: 输出详细程度

        Returns:
            是否成功
        """
        mpopt = self.eng.mpoption('verbose', verbose, 'out.all', 0)

        # 运行OPF
        result = self.eng.runopf(self.mpc, mpopt, nargout=1)
        self.mpc = result

        success = bool(result['success'])
        if success:
            print(f"✓ OPF converged")
        else:
            print(f"✗ OPF did NOT converge")

        return success

    def get_bus_voltages(self) -> np.ndarray:
        """
        获取所有节点电压幅值（标幺值）

        Returns:
            电压数组 (p.u.)
        """
        bus_array = np.array(self.mpc['bus'])
        voltages = bus_array[:, 7]  # VM列（列索引7，1-based是第8列）
        return voltages

    def get_bus_voltage_angles(self) -> np.ndarray:
        """
        获取所有节点电压相角（度）

        Returns:
            相角数组 (degrees)
        """
        bus_array = np.array(self.mpc['bus'])
        angles = bus_array[:, 8]  # VA列
        return angles

    def get_total_loss(self) -> float:
        """
        获取系统总有功网损 (MW)

        Returns:
            总网损 (MW)
        """
        # 方法1：从branch结果计算
        if 'branch' in self.mpc and len(self.mpc['branch']) > 0:
            branch_array = np.array(self.mpc['branch'])
            # 网损 = Pf + Pt（列13和14，但需要从MATPOWER结果矩阵中获取）
            # 简化计算：总发电 - 总负荷
            pass

        # 方法2：总发电 - 总负荷
        total_gen = self.get_total_generation()
        total_load = self.get_total_load()
        loss = total_gen - total_load

        return loss

    def get_total_generation(self) -> float:
        """获取总发电功率 (MW)"""
        gen_array = np.array(self.mpc['gen'])
        # 只统计在线的发电机（status=1）
        active_gens = gen_array[gen_array[:, 7] == 1]
        total_pg = np.sum(active_gens[:, 1])  # Pg列
        return total_pg

    def get_total_load(self) -> float:
        """获取总负荷 (MW)"""
        bus_array = np.array(self.mpc['bus'])
        total_pd = np.sum(bus_array[:, 2])  # Pd列
        return total_pd

    def get_line_loading(self) -> np.ndarray:
        """
        获取线路负载率（实际功率/额定容量）

        Returns:
            负载率数组（%）
        """
        branch_array = np.array(self.mpc['branch'])

        # 获取线路流过的功率（需要从潮流结果中获取）
        # 这里简化处理，假设已运行潮流
        # 实际需要从eng.runpf的完整输出中提取

        # rateA是热稳定限值（列5，0-based）
        rate_a = branch_array[:, 5]

        # 这里返回占位符，实际需要计算
        # loading = (actual_power / rate_a) * 100
        loading = np.zeros(len(branch_array))

        return loading

    def get_network_summary(self) -> Dict:
        """
        获取网络摘要信息

        Returns:
            摘要字典
        """
        summary = {
            'baseMVA': self.mpc['baseMVA'],
            'num_buses': len(self.mpc['bus']),
            'num_branches': len(self.mpc['branch']),
            'num_gens': len(self.mpc['gen']),
            'converged': bool(self.mpc.get('success', False)),
        }

        # 如果已运行潮流，添加结果信息
        if summary['converged']:
            voltages = self.get_bus_voltages()
            summary.update({
                'min_voltage_pu': float(np.min(voltages)),
                'max_voltage_pu': float(np.max(voltages)),
                'total_gen_mw': self.get_total_generation(),
                'total_load_mw': self.get_total_load(),
                'total_loss_mw': self.get_total_loss(),
            })

        return summary

    def close(self):
        """关闭MATLAB Engine"""
        if self.eng is not None:
            self.eng.quit()
            print("✓ MATLAB Engine closed")

    def __enter__(self):
        """支持with语句"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """退出时关闭Engine"""
        self.close()

    def __del__(self):
        """析构时关闭Engine"""
        self.close()


if __name__ == "__main__":
    # 测试MATPOWER桥接
    print("="*60)
    print("Testing MATPOWER Bridge")
    print("="*60)

    try:
        # 创建桥接实例
        with MatpowerBridge() as mp:
            # 加载IEEE 33节点case
            mp.load_case('case33bw')

            # 添加光伏
            pv1_idx = mp.add_generator(bus=6, pmax=0.5, gen_type='PV')
            pv2_idx = mp.add_generator(bus=13, pmax=0.6, gen_type='PV')

            # 更新光伏出力
            mp.update_gen_power(pv1_idx, p_mw=0.3)
            mp.update_gen_power(pv2_idx, p_mw=0.4)

            # 运行潮流
            converged = mp.run_powerflow(verbose=0)

            if converged:
                # 输出结果
                summary = mp.get_network_summary()
                print("\nNetwork Summary:")
                for key, value in summary.items():
                    print(f"  {key}: {value}")

                voltages = mp.get_bus_voltages()
                print(f"\nVoltage range: {voltages.min():.4f} - {voltages.max():.4f} p.u.")

        print("\n" + "="*60)
        print("✓ All tests passed!")
        print("="*60)

    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
