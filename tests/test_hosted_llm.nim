## Hosted calls must reach the native sidecar without provider credentials.
include "../src/ledger/llm"

block:
  putEnv("COWORLD_LLM_ENDPOINT", "http://127.0.0.1:9100/")
  putEnv("COWORLD_LLM_MODEL", "anthropic/claude-sonnet-4.6")
  putEnv("AWS_ENDPOINT_URL_BEDROCK_RUNTIME", "http://retired.invalid")
  putEnv("ANTHROPIC_API_KEY", "local-key-must-not-be-used")
  let client = newLlmClient(GameConfig(), PromptSelection())
  for slot in 0 .. 1:
    let request = client.requestFor("rules", "private view", slot)
    doAssert request.url == "http://127.0.0.1:9100/v1/messages"
    doAssert request.headers["X-Coworld-Player-Slot"] == $slot
    let body = parseJson(request.body)
    doAssert body["model"].getStr() == "anthropic/claude-sonnet-4.6"
    doAssert not body.hasKey("anthropic_version")
    doAssert not body.hasKey("output_config")
  echo "hosted sidecar routing and seat attribution passed"

block:
  ## Without COWORLD_LLM_MODEL the sidecar falls back to Haiku 5.5, which
  ## rejects sampling parameters, so the hosted body must not carry them.
  putEnv("COWORLD_LLM_ENDPOINT", "http://127.0.0.1:9100/")
  delEnv("COWORLD_LLM_MODEL")
  let client = newLlmClient(GameConfig(), PromptSelection())
  let request = client.requestFor("rules", "private view", 0)
  doAssert request.headers["anthropic-version"] == AnthropicVersion
  let body = parseJson(request.body)
  doAssert body["model"].getStr() == "anthropic/claude-haiku-5.5"
  for key in ["temperature", "top_p", "thinking", "output_config"]:
    doAssert not body.hasKey(key), key
  echo "hosted sidecar default model and request shape passed"
