# Bring your own LLM, and answer the call yourself

A voice agent whose model is **your endpoint**. One page holds the call, a camera, the parts of the pipeline lighting up as they work, and a box where you write what the agent says next.

The AssemblyAI Voice Agent API asks your endpoint for every turn and cannot tell that a person is answering. That is the point: with the words supplied by hand, nothing on screen can be blamed on a model. Turn detection deciding you have finished, barge-in cutting a reply off mid-word, the time between your click and speech — all of it is pipeline.

```sh
cp .env.example .env      # add ASSEMBLYAI_API_KEY
brew install cloudflared  # so AssemblyAI can reach your laptop
npm start                 # then open http://localhost:3200
```

No dependencies, Node 18 or later. Press **Call support**, say your order arrived spilled, and answer it yourself.

---

## What you are looking at

**The pipeline**, lit by the session's own events rather than by anything this process guesses:

| | lights when |
| --- | --- |
| Voice activity | `input.speech.started`, held until `input.speech.stopped` |
| Transcription | the first `transcript.user.delta` of a burst |
| Turn detection | `transcript.user` — the moment it decides you have finished |
| Thinker | a request reaches your endpoint |
| Speech | `reply.started` until `reply.done` |
| Interruption detection | you speak while it speaks, then green if `reply.done` returns `interrupted` |

Interruption hangs off voice activity rather than sitting in the row, because that is what it is: the same signal meaning something different mid-sentence. Its connector only animates while the agent has the floor. Talk over the agent to watch it fire.

**Your reply.** Every inference stops and waits for you: quick actions to click, free text to type, and *say nothing* — an empty completion, which is a real answer on a call and one no model will give you. The stream is answered immediately and kept warm, so the agent does not give up and ask twice while you type.

**Click the Thinker box** to hand the same call to AssemblyAI's own model, and again to take it back.

**Tune the agent** opens the config as JSON with every field `POST /v1/agents` accepts. Edit, apply, call again, hear the difference — turn detection thresholds, keyterms, transcription mode, voice focus.

## Two use cases

| | |
| --- | --- |
| **food claim · web** | A browser call about a delivery. The agent asks for photos, the camera opens itself, and each picture is described to whichever model is answering. |
| **ride review · phone** | An outbound call about a finished ride, returning three answers: a rating, one thing that could have been better, whether they would ride with that driver again. |

Switching to the phone use case **moves the number** to that agent, because a number rings one agent — swapping who answers is not a client-side toggle there.

Nothing recognises the photographs. The verdicts in `REVIEWS` are scripted, in order, and the image is passed through so a room can see it arrive. A demo claiming to recognise a photo would be lying: the gateway drops image content and the models confabulate — a solid red square came back as "blue", "brown" and "white" from four different models.

## How it fits together

```
you speak ─▶ AssemblyAI ─▶ POST {your tunnel}/v1/chat/completions
                                      │
                              the box on this page
                                      │
                 speech ◀── the words you typed, streamed back
```

`server.mjs` is the whole thing: an OpenAI-shaped endpoint, the page, and the publishing. `agents/*.jsonc` are request bodies for [`POST /v1/agents`](https://www.assemblyai.com/docs/voice-agents/voice-agent-api/create-agent), with `${VARS}` filled from `.env` so nothing secret sits in the JSON. The `-managed` twins are the same agents with the `llm` block removed.

Three modes live behind `BYO_MODE`: `you` (default), `rules` (a table of patterns answering in a fifth of a millisecond), and `model` (a proxy to the [LLM gateway](https://www.assemblyai.com/docs/llm-gateway/overview)).

## Environment

| | |
| --- | --- |
| `ASSEMBLYAI_API_KEY` | Required. Stays in this process and never reaches the page. |
| `BYO_PORT` | Defaults to 3200. |
| `BYO_MODE` | `you` · `rules` · `model`. |
| `BYO_MODEL` | Gateway model for `model` mode. Defaults to `gpt-4.1`. |
| `BYO_LLM_URL` | Your own public endpoint, instead of a tunnel. |
| `BYO_TUNNEL` | `off` to skip cloudflared. |
| `BYO_STRICT` | `1` to refuse a request whose api_key does not match. |

`BYO_LLM_URL` and `BYO_LLM_KEY` are written to `.env` on each run, since the tunnel hostname is new every time.

## Worth knowing before you demo

- **About one session in four never starts.** No error, no close: `session.update` simply goes unanswered. It happens to a stock agent on AssemblyAI's own model just as often, so it is not this endpoint. The page gives up after 4.5 seconds and takes a fresh session, twice, before saying so.
- **A quick tunnel URL is public while it is up.** This endpoint holds no key, no model and no upstream, and it checks the `api_key` the agent was published with. `BYO_STRICT=1` refuses a mismatch rather than reporting it.
- **Publishing retries.** AssemblyAI will not store a `base_url` that does not resolve yet, and a fresh tunnel takes a moment to reach public DNS.
- **Not every gateway model streams**, and voice needs streamed tokens. Gemini errors on `stream: true` and `gpt-oss` refuses it. Time to first token on the rest, measured: `qwen3-32B` 468ms, `gpt-4.1` 624ms, `gpt-5-nano` 810ms with `reasoning_effort: minimal` and 3.9s without, `claude-haiku-4-5` 1049ms.

Built on the [AssemblyAI Voice Agent API](https://www.assemblyai.com/docs/voice-agents/voice-agent-api). Sessions are billed to the key that publishes the agents.
