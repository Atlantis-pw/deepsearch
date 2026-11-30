"""
MySQL 数据库查询工具模块

封装数据库查询助手使用的三个 LangChain 工具：
list_sql_tables 用于发现真实表名，get_table_data 用于预览字段和样例数据，
execute_sql_query 用于在确认结构后执行自定义查询。
"""

import os
import re

from dotenv import load_dotenv
from langchain_core.tools import tool
from mysql.connector import Error,connect

from app.api.monitor import monitor

load_dotenv()

_READ_ONLY_STARTS = ("select", "with", "show", "describe", "desc", "explain")
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|truncate|create|grant|revoke|"
    r"load_file|into\s+outfile|into\s+dumpfile|for\s+update|load|call|do)\b",
    re.IGNORECASE,
)


def _strip_sql_comments(sql: str) -> str:
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    sql = re.sub(r"--[^\n]*", " ", sql)
    return sql


def validate_readonly_sql(sql: str, max_rows: int = 200) -> str:
    cleaned = _strip_sql_comments(sql).strip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("SQL 不能为空")
    if ";" in cleaned:
        raise ValueError("只允许单条 SQL")
    first = cleaned.split(None, 1)[0].lower()
    if first not in _READ_ONLY_STARTS:
        raise ValueError("只允许只读查询")
    if _FORBIDDEN.search(cleaned):
        raise ValueError("检测到写操作或危险关键字")
    if first in ("select", "with") and not re.search(r"\blimit\b", cleaned, re.I):
        cleaned += f" LIMIT {int(max_rows)}"
    return cleaned


#集中读取数据库配置，后续工具都复用此链接参数

def get_db_config():
    """
    从环境变量读取 MySQL 连接配置

    所有数据库工具都通过此函数拿到同一份连接参数，避免每个工具重复读取环境变量
    :return: mysql.connector.connect 可直接使用的连接参数
    """
    config = {
        "host": os.getenv("MYSQL_HOST", "localhost"),
        "port": int(os.getenv("MYSQL_PORT", "3306")),
        "user": os.getenv("MYSQL_USER"),
        "password": os.getenv("MYSQL_PASSWORD"),
        "database": os.getenv("MYSQL_DATABASE"),
        "charset": os.getenv("MYSQL_CHARSET", "utf8mb4"),
        "collation": os.getenv("MYSQL_COLLATION", "utf8mb4_unicode_ci"),
        "autocommit": True,
        "sql_mode": os.getenv("MYSQL_SQL_MODE", "TRADITIONAL"),
    }

    #去掉未配置的可选项，避免把None传给mysql.connector 造成连接参数异常
    config = {k:v for k,v in config.items() if v is not None}

     # user/password/database 是本教程工具能正常查询业务库的最小必要配置
    required_keys = ["user", "password", "database"]
    missing_keys = [k for k in required_keys if k not in config]
    if missing_keys:
        raise ValueError(f"缺失数据库核心配置：{', '.join(missing_keys)}")

    return config

@tool
def list_sql_tables()->str:
    """
    查询当前数据库中所有可用表

    作用：让模型先识别真实可用的表名，方便后续预览表结构和编写自定义 SQL。
    :return: 有表：可用的表有：表1,表2,表3...
             没有表：没有可用的表
             出现异常：查询出现异常：异常信息
    """

    #埋点：工具一被调用，前端可以展示当前正在查询数据库
    monitor.report_tool(
        tool_name="数据库表名查询工具:list_sql_tables",
        args={}
    )

    #MySQL 查询的固定步骤
    #1、创建连接
    #2、创建cursor
    #3、执行SQL
    #4、获取返回结果
    #5、释放连接和cursor资源
    
    try:
        #加载数据库连接信息
        config = get_db_config()
        # 使用 with 管理连接和游标，查询结束后自动释放数据库资源
        with connect(**config) as conn:
            with conn.cursor() as cursor:
                sql = "SHOW TABLES"
                cursor.execute(sql)

                # SHOW TABLES 返回形如：[("drugs",), ("inventory",), ("sales_records",)]
                tables = cursor.fetchall()
                if not tables:
                    return "没有可用的列表"    

                #取每个元组的第一个元素，拼成模型容易阅读的表名列表
                table_names = [table[0] for table in tables]
                return f"可用的表有：{', '.join(table_names)}"
    except Error as e:
         return f"查询出现异常：{str(e)}"
    except ValueError as e:
        return f"数据库配置异常：{str(e)}"




@tool
def get_table_data(table_name:str)->str:
    """
    查询指定表的前 100 行数据

    当前工具调用之前，应先调用 list_sql_tables 完成表名校验。
    此工具的作用：
    1. 完成单表样例数据查询
    2. 为多表查询提供表结构信息和数据格式参考
    :param table_name: 表名
    :return: CSV 格式数据
             1. 第一行是列信息，列之间使用英文逗号分隔
             2. 第二行开始是表数据，值之间也使用英文逗号分隔
             3. 行和行之间使用 \n 分隔
             4. 至多查询 100 条表数据
             例如：
                id,name,age\n -> 列头
                1,张三,18\n
                1,张三,18\n
                1,张三,18\n -> 至多查询 100 条
    """

    monitor.report_tool(
        tool_name="数据库表查询工具:get_table_data",
        args={"table_name":table_name}
    )

    # 表名只允许字母、数字、下划线，防止模型把特殊字符拼进 SQL
    if not table_name or not all(c.isalnum() or c == "_" for c in table_name):
        return f"表名不合法：{table_name}"

    try:
        config = get_db_config()
        with connect(**config) as conn:
            with conn.cursor() as cursor:
                sql = f"select * from {table_name} limit 100"
                cursor.execute(sql)

                # cursor.description 保存查询结果的列元信息
                # 例如：[("id", ...), ("name", ...), ("age", ...)]
                # 如果 SQL 没有结果集，description 可能为 None
                description = cursor.description
                if not description:
                    return f"数据表{table_name} 暂无数据"

                #只取每个列信息元组的第一个元素 -->列名
                #["id","name"]
                columns = [desc[0] for desc in description]

                rows = cursor.fetchall()

                #把每一行数据从元组转换成csv行文本
                #(1,张三,18) -> “1，张三，18”
                results = [",".join(map(str,row)) for row in rows]

                # columns 组成 CSV 头部，rows 组成 CSV 数据体
                # 最终返回：
                # id,name,age
                # 1,张三,18

                header_str = ",".join(columns)
                data_str = "\n".join(results)
                return f"{header_str}\n{data_str}"
    except Error as e:
        return f"查询出现异常：{str(e)}"
    except ValueError as e:
        return f"数据库配置异常：{str(e)}"



@tool
def execute_sql_query(query: str) -> str:
    """执行自定义只读 SQL 查询。执行前应先确认表名和字段。"""
    monitor.report_tool(
        tool_name="数据库表数据查询工具：execute_sql_query",
        args={"query": query},
    )
    try:
        safe_query = validate_readonly_sql(query)
        config = get_db_config()
        with connect(**config) as conn:
            with conn.cursor() as cursor:
                try:
                    cursor.execute("SET SESSION MAX_EXECUTION_TIME=5000")
                except Error:
                    pass

                cursor.execute(safe_query)
                description = cursor.description
                if not description:
                    return f"执行自定义SQL语句没有查询结果，SQL为{safe_query}"

                columns = [desc[0] for desc in description]
                rows = cursor.fetchall()
                results = [",".join(map(str, row)) for row in rows]
                header_str = ",".join(columns)
                data_str = "\n".join(results)
                return f"{header_str}\n{data_str}"
    except ValueError as e:
        return f"SQL 被拒绝：{str(e)}"
    except Error as e:
        return f"查询出现异常:{str(e)}"

if __name__ == "__main__":
    # 本地调试入口：直接运行本文件可验证 .env 中的 MySQL 连接配置是否可用
    print(
        execute_sql_query.invoke(
            {
                "query": "SELECT * FROM `drugs` dgs join sales_records srd on dgs.drug_id = srd.drug_id"
            }
        )
    )