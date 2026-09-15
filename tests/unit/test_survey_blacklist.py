from agent_first_browse.actions.tools import is_blacklisted_survey_url


def test_walr_remains_blacklisted_when_environment_adds_custom_urls(monkeypatch):
    monkeypatch.setenv("SURVEY_BLACKLISTED_URLS", "https://other-panel.test/dead")

    assert is_blacklisted_survey_url("https://welcome.eu.walr.com/") is True
    assert is_blacklisted_survey_url("https://welcome.eu.walr.com/redirect?offer=1") is True


def test_custom_blacklisted_hosts_continue_to_be_supported(monkeypatch):
    monkeypatch.setenv("SURVEY_BLACKLISTED_URLS", "https://other-panel.test/dead")

    assert is_blacklisted_survey_url("https://other-panel.test/dead") is True
