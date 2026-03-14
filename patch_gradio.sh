python3 - << 'PYEOF'
path = ".venv/lib/python3.11/site-packages/gradio_client/utils.py"
with open(path, "r") as f:
    content = f.read()
old = "def get_type(schema):\n"
new = "def get_type(schema):\n        if not isinstance(schema, dict): return \"Any\"\n"
content = content.replace(old, new)
with open(path, "w") as f:
    f.write(content)
print("Patch OK")
PYEOF
