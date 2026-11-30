import pytest

from app.tools.db_tools import validate_readonly_sql


def test_select_gets_limit():
    assert validate_readonly_sql("SELECT * FROM drugs") == "SELECT * FROM drugs LIMIT 200"


def test_existing_limit_is_kept():
    assert "LIMIT 5" in validate_readonly_sql("SELECT * FROM drugs LIMIT 5")


def test_with_is_allowed():
    sql = "WITH x AS (SELECT 1) SELECT * FROM x"
    assert validate_readonly_sql(sql).endswith("LIMIT 200")


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM drugs",
        "UPDATE drugs SET brand_name = 'x'",
        "DROP TABLE drugs",
        "SELECT * FROM drugs; DROP TABLE drugs",
        "WITH x AS (DELETE FROM drugs RETURNING *) SELECT * FROM x",
        "SELECT LOAD_FILE('/etc/passwd')",
        "SELECT * FROM drugs INTO OUTFILE '/tmp/x'",
    ],
)
def test_writes_are_rejected(sql):
    with pytest.raises(ValueError):
        validate_readonly_sql(sql)
