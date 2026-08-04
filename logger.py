import os
import os.path as osp
import time
import logging
import torch.distributed as dist


def setup_logger(logpth):
    # ===============================
    # 1. 确保日志目录存在（关键修复）
    # ===============================
    os.makedirs(logpth, exist_ok=True)

    # ===============================
    # 2. 生成带时间戳的日志文件名
    # ===============================
    logfile = 'A2RNet-{}.log'.format(time.strftime('%Y-%m-%d-%H-%M-%S'))
    logfile = osp.join(logpth, logfile)

    # ===============================
    # 3. 日志格式
    # ===============================
    FORMAT = '%(levelname)s %(filename)s(%(lineno)d): %(message)s'

    # ===============================
    # 4. 日志等级（兼容分布式）
    # ===============================
    log_level = logging.INFO
    if dist.is_initialized() and not dist.get_rank() == 0:
        log_level = logging.ERROR

    # ===============================
    # 5. 基础 logging 配置（写文件）
    # ===============================
    logging.basicConfig(
        level=log_level,
        format=FORMAT,
        filename=logfile
    )

    # ===============================
    # 6. 同时输出到终端
    # ===============================
    logging.root.addHandler(logging.StreamHandler())
