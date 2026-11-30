"""SQLite 会话检查点的生命周期管理，不自行实现数据库读写协议。"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import os
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = PROJECT / 'app/data/memory/checkpoints.sqlite'


@asynccontextmanager
async def open_checkpointer(db_path: str | Path | None = None) -> AsyncIterator[AsyncSqliteSaver]:
    """打开检查点并保持连接有效，退出上下文时自动关闭。

    db_path 优先于 MEMORY_CHECKPOINT_PATH；相对路径以项目根目录为基准。
    默认保存在 app/data/memory/checkpoints.sqlite，调用之前不创建目录或连接。
    LangGraph 使用 configurable.thread_id 区分会话，本函数不生成或替换该 ID。
    检查点保存图状态，不会自动提取用户偏好或生成项目长期记忆。
    """
    load_dotenv(PROJECT / '.env')
    configured = db_path if db_path is not None else os.getenv('MEMORY_CHECKPOINT_PATH') or DEFAULT_PATH
    if not str(configured).strip():
        raise ValueError('检查点路径不能为空')
    path = Path(configured).expanduser()
    if not path.is_absolute():
        path = PROJECT / path
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    # 框架负责建表、序列化、WAL 和检查点恢复；连接贯穿服务整个生命周期。
    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        await saver.setup()
        yield saver
