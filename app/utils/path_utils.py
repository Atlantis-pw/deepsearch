import os
from pathlib import Path
from typing import Optional

# 以文件自身位置为锚点，避免依赖进程启动目录（CWD）
APP_ROOT = Path(__file__).resolve().parents[1]  # deepsearch/app/


def resolve_session_path(filename: str, session_dir: str) -> Path:
    """Resolve a filename inside session_dir; reject traversal and absolute escapes."""
    session = Path(session_dir).resolve()
    raw = Path(filename)
    candidate = raw if raw.is_absolute() else session / raw
    resolved = candidate.resolve()
    if not resolved.is_relative_to(session):
        raise ValueError(f"path escapes session directory: {filename}")
    if resolved.name.startswith("."):
        raise ValueError(f"refusing to read hidden/sensitive file: {filename}")
    return resolved


def resolve_path(filename:str,session_dir:Optional[str] = None,allow_external:bool = True)->str:
    '''解析文件路径，并尽量把任务产物限制在当前会话目录中'''

    path = Path(filename)
    path_str = filename.replace("\\","/")

    #大模型通常返回/workspace、/mnt/data   这类沙箱路径，本地项目需要先剥离虚拟前缀

    for prefix in ["/workspace","/mnt/data","/home/user"]:
        if path_str.startswith(prefix):
            cleaned = path_str[len(prefix):].strip("/") #strip只能移除首尾字符
            path = Path(cleaned)
            path_str = str(path).replace("\\", "/")
            break

    # updated/ 用于存放用户上传文件，按项目根目录解析，而不是进程启动目录
    parts_str = path_str.lstrip("/").split("/")
    if "updated" in parts_str:
        relative_part = "/".join(parts_str[parts_str.index("updated"):])
        return str((APP_ROOT / relative_part).resolve())

    #未传入会话目录时，只做普通的路径解析
    if not session_dir:
        return str(path.resolve())


    session_path = Path(session_dir).resolve() # resolve 删除.之类的，并将其转换为从文件系统根目录开始的完整路径。
    session_name = session_path.name #path的属性，/ 的 最后一个 就是文件名
    is_unix_abs = path_str.startswith("/")

    if path.is_absolute() or (os.name == 'nt' and is_unix_abs):
        # Windows 下 "/xxx" 没有盘符，按会话目录内的相对路径处理
        if os.name == 'nt' and is_unix_abs and not path.drive:
            full_path = session_path / path_str.lstrip("/")
        else:
            full_path = path.resolve()

        try:
            if session_path in full_path.parents or full_path == session_path:
                return _fix_nested_session_path(full_path,session_path,session_name)

        except Exception:
            pass

        # 读取外部资源默认放行；写操作应传 allow_external=False，把文件收敛回会话目录
        if allow_external:
            return str(full_path)
        return str(session_path / Path(path_str).name)

    parts = path.parts
    # 避免模型把 session 名或 output 前缀重复拼到当前会话目录里
    if session_name in parts:
        return str(session_path / path.name)

    if parts and parts[0] == "output":
        return str(session_path / path.name)

    return str(session_path / path)

def _fix_nested_session_path(
    full_path: Path,
    session_path: Path,
    session_name: str,
) -> str:
    """
    修正 session_xxx/session_xxx/file.md 这类重复嵌套路径
    """
    parts = full_path.parts
    for index in range(len(parts) - 1):
        if parts[index] == session_name and parts[index + 1] == session_name:
            return str(session_path / full_path.name)
    return str(full_path)