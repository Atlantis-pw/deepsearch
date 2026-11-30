# tests/test_smoke.py
def test_package_imports():
    import app
    import app.rag
    import app.memory

    assert app.__name__ == "app"
    assert app.rag.__name__ == "app.rag"
