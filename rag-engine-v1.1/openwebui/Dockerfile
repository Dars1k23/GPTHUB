FROM ghcr.io/open-webui/open-webui:main
RUN python -m pip install --no-cache-dir --no-deps \
    pymorphy3==2.0.6 pymorphy3-dicts-ru==2.4.417150.4580142 DAWG2-Python==0.9.0
COPY rag_identity.py /app/backend/open_webui/rag_identity.py
COPY rag_memory.py /app/backend/open_webui/rag_memory.py
COPY profile_facts.py /app/backend/open_webui/profile_facts.py
RUN python - <<'PY'
from pathlib import Path

# Only the final Chat Completions destination has a trusted user and a resolved URL.
router = Path("/app/backend/open_webui/routers/openai.py")
source = router.read_text()
anchor = "    requested_model = payload.get('model')\n"
if source.count(anchor) != 1:
    raise SystemExit("Open WebUI changed its chat router. Review the RAG integration.")
source = source.replace(anchor, anchor + """    from open_webui.rag_identity import add_identity
    await add_identity(request_url, headers, user, payload, metadata)
""")
router.write_text(source)

# Our provider performs retrieval itself, including native document attachments.
middleware = Path("/app/backend/open_webui/utils/middleware.py")
source = middleware.read_text()
anchor = "    file_context_enabled = is_file_context_enabled(model, metadata)\n"
if source.count(anchor) != 1:
    raise SystemExit("Open WebUI changed its file handling. Review the RAG integration.")
source = source.replace(anchor, anchor + """    if form_data.get('model') == 'gpthub-rag':
        file_context_enabled = False
""")
# Send the access-filtered catalog as structured data, including on tool follow-ups.
anchor = "        if skill_tools_enabled and skill_manifest:\n"
if source.count(anchor) != 1:
    raise SystemExit("Open WebUI changed skill discovery. Review the RAG integration.")
source = source.replace(anchor, """        if form_data.get('model') == 'gpthub-rag' and skill_tools_enabled:
            metadata['rag_skills'] = [
                {'id': skill.id, 'name': skill.name, 'description': skill.description or ''}
                for skill in available_skills
            ] + [
                {'id': skill['id'], 'name': skill['name'], 'description': skill.get('description') or ''}
                for skill in machine_skills
            ]
        elif skill_tools_enabled and skill_manifest:
""")
compile(source, str(middleware), "exec")
middleware.write_text(source)

# Enable inline visuals for the RAG model unless the administrator overrides it.
tools = Path("/app/backend/open_webui/utils/tools.py")
source = tools.read_text()
anchor = "is_builtin_tool_enabled('visualizations', False)"
if source.count(anchor) != 1:
    raise SystemExit("Open WebUI changed its visualization settings. Review the RAG integration.")
source = source.replace(anchor, "is_builtin_tool_enabled('visualizations', model.get('id') == 'gpthub-rag')")
tools.write_text(source)
PY
