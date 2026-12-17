// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `fallbacks` on `passthrough` routes: when the primary target fails with a retryable
//! error, the request moves to the listed targets in order.

use serde_json::json;
use switchyard_protocol::{Request, text_request};
use switchyard_runner::Runner;
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

// Nothing listens on port 1, so calls through `down` fail with a transport error.
fn config(endpoint: &str, route: &str) -> String {
    format!(
        r#"
schema_version = 1
[llm_clients.down]
format = "openai_chat"
base_url = "http://127.0.0.1:1/v1"
max_retries = 0
[llm_clients.gw]
format = "openai_chat"
base_url = "{endpoint}/v1"
max_retries = 0
[targets.local]
id = "local/model"
llm_client = "down"
[targets.broken]
id = "broken/model"
llm_client = "gw"
[targets.frontier]
id = "frontier/model"
llm_client = "gw"
[routes.main]
id = "main"
type = "passthrough"
{route}
"#
    )
}

fn chat(model: &str, content: &str) -> serde_json::Value {
    json!({
        "id": "c1", "object": "chat.completion", "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}]
    })
}

async fn mount(server: &MockServer, broken_calls: u64, frontier_calls: u64) {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({"model": "broken/model"})))
        .respond_with(
            ResponseTemplate::new(503).set_body_json(json!({"error": {"message": "down"}})),
        )
        .expect(broken_calls)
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
        llm_request: text_request(None, "hello"),
        ..Request::default()
    }
}

#[tokio::test]
async fn unreachable_primary_completes_on_fallback() -> Result<(), Box<dyn std::error::Error>> {
    let server = MockServer::start().await;
    mount(&server, 0, 1).await;
    let runner = Runner::from_toml(&config(
        &server.uri(),
        r#"target = "local"
fallbacks = ["frontier"]"#,
    ))?;
    let output = runner
        .route("main")
        .unwrap()
        .execute(request(), None)
        .await?;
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
async fn fallbacks_are_tried_in_order() -> Result<(), Box<dyn std::error::Error>> {
    let server = MockServer::start().await;
    mount(&server, 1, 1).await;
    let runner = Runner::from_toml(&config(
        &server.uri(),
        r#"target = "local"
fallbacks = ["broken", "frontier"]"#,
    ))?;
    let output = runner
        .route("main")
        .unwrap()
        .execute(request(), None)
        .await?;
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
async fn single_target_route_does_not_fail_over() -> Result<(), Box<dyn std::error::Error>> {
    let server = MockServer::start().await;
    mount(&server, 0, 0).await;
    let runner = Runner::from_toml(&config(&server.uri(), r#"target = "local""#))?;
    let result = runner.route("main").unwrap().execute(request(), None).await;
    assert!(
        result.is_err(),
        "a route without fallbacks must surface the failure"
    );
    server.verify().await;
    Ok(())
}

#[tokio::test]
async fn single_target_route_serves_its_target() -> Result<(), Box<dyn std::error::Error>> {
    let server = MockServer::start().await;
    mount(&server, 0, 1).await;
    let runner = Runner::from_toml(&config(&server.uri(), r#"target = "frontier""#))?;
    let output = runner
        .route("main")
        .unwrap()
        .execute(request(), None)
        .await?;
    assert_eq!(output.selected_model, "frontier");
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

#[test]
fn unknown_fallback_is_rejected_at_load() {
    let source = config(
        "http://127.0.0.1:1",
        r#"target = "local"
fallbacks = ["missing"]"#,
    );
    let error = match Runner::from_toml(&source) {
        Ok(_) => panic!("an unknown fallback must not load"),
        Err(error) => error.to_string(),
    };
    assert!(error.contains("unknown target missing"), "{error}");
}
