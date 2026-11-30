"""检查点的路径配置与连接关闭，不调用模型或外部服务。"""

import pytest

from app.memory import checkpointer


@pytest.mark.asyncio
async def test_path_is_relative_to_project_and_connection_is_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpointer, 'PROJECT', tmp_path)
    monkeypatch.setattr(checkpointer, 'load_dotenv', lambda *args: None)
    monkeypatch.setenv('MEMORY_CHECKPOINT_PATH', 'state/checkpoints.sqlite')
    async with checkpointer.open_checkpointer() as saver:
        connection = saver.conn
        assert (tmp_path / 'state/checkpoints.sqlite').is_file()
        async with connection.execute('SELECT 1') as cursor:
            assert await cursor.fetchone() == (1,)
    with pytest.raises(ValueError, match='no active connection'):
        await connection.execute('SELECT 1')


@pytest.mark.asyncio
async def test_explicit_path_wins_and_closes_on_exception(tmp_path, monkeypatch):
    monkeypatch.setenv('MEMORY_CHECKPOINT_PATH', str(tmp_path / 'unused.sqlite'))
    with pytest.raises(RuntimeError, match='模拟任务异常'):
        async with checkpointer.open_checkpointer(tmp_path / 'actual.sqlite') as saver:
            connection = saver.conn
            raise RuntimeError('模拟任务异常')
    assert not (tmp_path / 'unused.sqlite').exists()
    with pytest.raises(ValueError, match='no active connection'):
        await connection.execute('SELECT 1')
