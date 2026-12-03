"""Guard the public profile and preserve a reproducible source-only release."""
import re
from src import config


def test_public_metadata_has_no_private_profile():
    assert config.PROJECT_TITLE=="Stochastic Mini Projects"
    assert not any(hasattr(config,key) for key in ["GROUP_MEMBERS","INSTITUTION","INSTRUCTOR","COURSE","TERM"])


def test_public_text_has_no_student_identifiers_or_local_user_paths():
    for directory in ["src","pages","docs"]:
        for path in (config.ROOT/directory).rglob("*"):
            if path.suffix not in {".py",".md"}:continue
            text=path.read_text(encoding="utf-8-sig")
            assert not re.search(r"\b\d{2}[A-Z]-\d{4}\b",text),path
            assert not re.search(r"[A-Z]:[\\/]Users[\\/]",text),path
