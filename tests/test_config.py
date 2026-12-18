

def test_old_default_persona_line_is_migrated(tmp_path):
    import yaml
    from voice_assistant.config import Settings, SettingsStore
    s = Settings()
    s.assistant.persona = ("Be nice.\nYou have no tools yet: you cannot change settings, open apps or files, or act "
                           "on the computer. If asked to, say so and tell the user how to do it.")
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump(s.to_dict(), width=60), encoding="utf-8")
    loaded = SettingsStore(p).load().assistant.persona
    assert "no tools yet" not in loaded and "act on the computer yourself" in loaded and "Be nice." in loaded
