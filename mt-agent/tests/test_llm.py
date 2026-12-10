from mt_agent.llm.factory import PROXY_PREFIX, proxy_model_name


def test_prefixes_provider_prefixed_proxy_route():
    assert proxy_model_name("azure/gpt-6-luna") == "litellm_proxy/azure/gpt-6-luna"


def test_prefixes_bare_proxy_route():
    assert proxy_model_name("mimo-2.6-flash") == "litellm_proxy/mimo-2.6-flash"


def test_keeps_existing_prefix():
    assert proxy_model_name(PROXY_PREFIX + "azure/gpt-6-luna") == PROXY_PREFIX + "azure/gpt-6-luna"
