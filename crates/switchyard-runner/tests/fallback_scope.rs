// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `fallback_scope` on custom `llm_classifier` routes: `group` keeps failover inside the
//! routed group, so a request routed to a local model never reaches a frontier model.

use serde_json::json;
use switchyard_protocol::{Request, text_request};
use switchyard_runner::Runner;
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn config(endpoint: &str, extra: &str) -> String {
    format!(
        r#"
schema_version = 1
[llm_clients.gw]
format = "openai_chat"
base_url = "{endpoint}/v1"
max_retries = 0
[targets.judge]
id = "judge/model"
llm_client = "gw"
[targets.local]
id = "local/model"
llm_client = "gw"
[targets.frontier]
id = "frontier/model"
llm_client = "gw"
[routes.general]
id = "general"
type = "llm_classifier"
mode = "custom"
default_target = "local"
{extra}
prompt = "Pick local or frontier."
response_schema = '''{{"type":"object","properties":{{"decision":{{"type":"object","properties":{{"target":{{"type":"string","enum":["local","frontier"]}}}},"required":["target"],"additionalProperties":false}}}},"required":["decision"],"additionalProperties":false}}'''
[routes.general.models]
judge = ["judge"]
local = ["local"]
frontier = ["frontier"]
any = ["local", "frontier"]
[routes.general.policy]
type = "target_selector"
selector = "/decision/target"
"#
    )
}

fn chat(model: &str, content: &str) -> serde_json::Value {
    json!({
        "id": "c1", "object": "chat.completion", "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}]
    })
}

async fn mount(server: &MockServer, verdict: &str, frontier_calls: u64) {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({"model": "judge/model"})))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat("judge/model", verdict)))
        .mount(server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({"model": "local/model"})))
        .respond_with(
            ResponseTemplate::new(500).set_body_json(json!({"error": {"message": "down"}})),
        )
        .expect(1)
        .mount(server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({"model": "frontier/model"})))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(chat("frontier/model", "frontier answer")),
        )
        .expect(frontier_calls)
        .mount(server)
        .await;
}

fn request() -> Request {
    Request {
        llm_request: text_request(None, "Summarize this borrower's bank statements."),
        ..Request::default()
    }
}

const LOCAL_VERDICT: &str = r#"{"decision":{"target":"local"}}"#;

#[tokio::test]
async fn group_scope_never_falls_through_to_frontier() -> Result<(), Box<dyn std::error::Error>> {
    let server = MockServer::start().await;
    mount(&server, LOCAL_VERDICT, 0).await;
    let runner = Runner::from_toml(&config(&server.uri(), r#"fallback_scope = "group""#))?;
    let result = runner
        .route("general")
        .unwrap()
        .execute(request(), None)
        .await;
    assert!(result.is_err(), "local failure must surface, not fail over");
    server.verify().await;
    Ok(())
}

#[tokio::test]
async fn default_any_scope_still_fails_over() -> Result<(), Box<dyn std::error::Error>> {
    let server = MockServer::start().await;
    mount(&server, LOCAL_VERDICT, 1).await;
    let runner = Runner::from_toml(&config(&server.uri(), ""))?;
    let output = runner
        .route("general")
        .unwrap()
        .execute(request(), None)
        .await?;
    // `selected_model` is the routing decision; the answer came from the fallback.
    assert_eq!(output.selected_model, "local");
    assert_eq!(
        output
            .response
            .served_model()
            .map(|model| model.to_string()),
        Some("frontier".to_string())
    );
    server.verify().await;
    Ok(())
}

#[tokio::test]
async fn group_scope_holds_for_default_target_on_unparseable_verdict()
-> Result<(), Box<dyn std::error::Error>> {
    let server = MockServer::start().await;
    // Not JSON: the route uses default_target ("local"), whose failure must not fail over.
    mount(&server, "no verdict here", 0).await;
    let runner = Runner::from_toml(&config(&server.uri(), r#"fallback_scope = "group""#))?;
    let result = runner
        .route("general")
        .unwrap()
        .execute(request(), None)
        .await;
    assert!(result.is_err());
    server.verify().await;
    Ok(())
}

#[test]
fn fallback_scope_is_rejected_outside_custom_and_direct() {
    let source = r#"
schema_version = 1
[llm_clients.gw]
format = "openai_chat"
base_url = "http://127.0.0.1:1/v1"
[targets.judge]
id = "judge/model"
llm_client = "gw"
[targets.strong]
id = "strong/model"
llm_client = "gw"
[targets.weak]
id = "weak/model"
llm_client = "gw"
[routes.cap]
id = "cap"
type = "llm_classifier"
mode = "capability"
classifier_target = "judge"
strong_target = "strong"
weak_target = "weak"
base_threshold = 0.5
fallback_scope = "group"
"#;
    let error = match Runner::from_toml(source) {
        Ok(_) => panic!("fallback_scope on a capability route must not load"),
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("fallback_scope requires mode custom or direct"),
        "{error}"
    );
}
