/**
 * API Route Handlers
 *
 * Implements OpenAI-compatible endpoints using Claude Agent SDK.
 * Replaces subprocess-per-request with SDK query() + session resumption.
 */

import type { Request, Response } from "express";
import { v4 as uuidv4 } from "uuid";
import { createHash } from "crypto";
import { SDKProvider } from "../sdk/provider.js";
import { extractModel, extractTextContent } from "../adapter/openai-to-cli.js";
import { createDoneChunk } from "../adapter/cli-to-openai.js";
import { sessionManager } from "../session/manager.js";
import type { OpenAIChatRequest, OpenAIChatMessage } from "../types/openai.js";

/**
 * Extract the user's latest message from the OpenAI messages array.
 * For multi-turn, the SDK handles history via session resumption —
 * we only need to send the newest user message.
 */
function extractLatestUserMessage(messages: OpenAIChatMessage[]): string {
  // Walk backwards to find the last user message
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i].role === "user") {
      return extractTextContent(messages[i].content);
    }
  }
  // Fallback: concatenate all messages (first request in conversation)
  return messages.map((m) => extractTextContent(m.content)).join("\n");
}

/**
 * Build the full prompt for a new session (no prior session ID).
 * Includes system message + conversation history so the SDK has full context.
 */
function buildFullPrompt(messages: OpenAIChatMessage[]): string {
  const parts: string[] = [];
  for (const msg of messages) {
    const text = extractTextContent(msg.content);
    switch (msg.role) {
      case "system":
        parts.push(`<system>\n${text}\n</system>\n`);
        break;
      case "user":
        parts.push(text);
        break;
      case "assistant":
        parts.push(`<previous_response>\n${text}\n</previous_response>\n`);
        break;
    }
  }
  return parts.join("\n").trim();
}

/**
 * Derive a stable conversation ID from the messages array.
 * Hashes the system message content — this is unique per agent/conversation
 * and stays constant across requests in the same conversation.
 * Falls back to hashing the first user message if no system message exists.
 */
function deriveConversationId(messages: OpenAIChatMessage[]): string {
  const systemMsg = messages.find((m) => m.role === "system");
  const seed = systemMsg
    ? extractTextContent(systemMsg.content)
    : extractTextContent(messages[0]?.content ?? "");
  return createHash("sha256").update(seed).digest("hex").slice(0, 32);
}

/**
 * Handle POST /v1/chat/completions
 *
 * Main endpoint for chat requests, supports both streaming and non-streaming.
 * Uses Claude Agent SDK with session resumption for multi-turn conversations.
 */
export async function handleChatCompletions(
  req: Request,
  res: Response,
): Promise<void> {
  const requestId = uuidv4().replace(/-/g, "").slice(0, 24);
  const body = req.body as OpenAIChatRequest;
  const stream = body.stream === true;

  try {
    // Validate request
    if (
      !body.messages ||
      !Array.isArray(body.messages) ||
      body.messages.length === 0
    ) {
      res.status(400).json({
        error: {
          message: "messages is required and must be a non-empty array",
          type: "invalid_request_error",
          code: "invalid_messages",
        },
      });
      return;
    }

    const model = extractModel(body.model);

    // Session management: derive a stable conversation ID.
    // Pi-ai doesn't send a `user` field, so we hash the system message
    // (which is unique per agent and constant across the conversation).
    // This ensures the same agent always resumes the same SDK session.
    const conversationId = body.user || deriveConversationId(body.messages);
    const existingSession = sessionManager.get(conversationId);
    const sdkSessionId = existingSession?.claudeSessionId;

    console.error(
      `[Routes] model=${model} convId=${conversationId.slice(0, 12)}… resume=${sdkSessionId ? sdkSessionId.slice(0, 8) + "…" : "new"} msgs=${body.messages.length}`,
    );

    // If we have an existing session, send only the latest user message.
    // The SDK's session resumption handles conversation history.
    // If no session, send the full prompt with all context.
    const prompt = sdkSessionId
      ? extractLatestUserMessage(body.messages)
      : buildFullPrompt(body.messages);

    const provider = new SDKProvider();

    if (stream) {
      await handleStreamingResponse(
        res,
        provider,
        prompt,
        model,
        sdkSessionId,
        requestId,
        conversationId,
      );
    } else {
      await handleNonStreamingResponse(
        res,
        provider,
        prompt,
        model,
        sdkSessionId,
        requestId,
        conversationId,
      );
    }
  } catch (error) {
    const message = error instanceof Error ? error.message : "Unknown error";
    console.error("[handleChatCompletions] Error:", message);

    if (!res.headersSent) {
      res.status(500).json({
        error: {
          message,
          type: "server_error",
          code: null,
        },
      });
    }
  }
}

/**
 * Handle streaming response (SSE)
 */
async function handleStreamingResponse(
  res: Response,
  provider: SDKProvider,
  prompt: string,
  model: string,
  sessionId: string | undefined,
  requestId: string,
  conversationId: string,
): Promise<void> {
  // Set SSE headers
  res.setHeader("Content-Type", "text/event-stream");
  res.setHeader("Cache-Control", "no-cache");
  res.setHeader("Connection", "keep-alive");
  res.setHeader("X-Request-Id", requestId);

  // Flush headers immediately to establish SSE connection
  res.flushHeaders();

  // Send initial comment to confirm connection is alive
  res.write(":ok\n\n");

  return new Promise<void>((resolve) => {
    let isFirst = true;
    let lastModel = "claude-sonnet-4";
    let isComplete = false;

    // Handle client disconnect
    res.on("close", () => {
      if (!isComplete) {
        provider.abort();
      }
      resolve();
    });

    // Handle streaming text deltas
    provider.on("delta", (text: string) => {
      if (text && !res.writableEnded) {
        const chunk = {
          id: `chatcmpl-${requestId}`,
          object: "chat.completion.chunk",
          created: Math.floor(Date.now() / 1000),
          model: lastModel,
          choices: [
            {
              index: 0,
              delta: {
                role: isFirst ? ("assistant" as const) : undefined,
                content: text,
              },
              finish_reason: null,
            },
          ],
        };
        res.write(`data: ${JSON.stringify(chunk)}\n\n`);
        isFirst = false;
      }
    });

    // Handle session ID assignment
    provider.on("session", (newSessionId: string) => {
      // Store session mapping for future resumption
      sessionManager.getOrCreate(conversationId, model);
      const mapping = sessionManager.get(conversationId);
      if (mapping) {
        mapping.claudeSessionId = newSessionId;
        sessionManager.save().catch((err) =>
          console.error("[Session] Save error:", err),
        );
      }
    });

    // Handle final result
    provider.on("result", (data) => {
      isComplete = true;
      lastModel = normalizeModelName(data.model);

      // Update session mapping
      if (data.sessionId) {
        const mapping = sessionManager.get(conversationId);
        if (mapping) {
          mapping.claudeSessionId = data.sessionId;
          mapping.lastUsedAt = Date.now();
          sessionManager.save().catch((err) =>
            console.error("[Session] Save error:", err),
          );
        } else {
          // First time — create the mapping with the real session ID
          sessionManager.getOrCreate(conversationId, model);
          const newMapping = sessionManager.get(conversationId);
          if (newMapping) {
            newMapping.claudeSessionId = data.sessionId;
            sessionManager.save().catch((err) =>
              console.error("[Session] Save error:", err),
            );
          }
        }
      }

      if (!res.writableEnded) {
        const doneChunk = createDoneChunk(requestId, lastModel);
        res.write(`data: ${JSON.stringify(doneChunk)}\n\n`);
        res.write("data: [DONE]\n\n");
        res.end();
      }
      resolve();
    });

    // Handle errors
    provider.on("error", (error: Error) => {
      console.error("[Streaming] Error:", error.message);
      if (!res.writableEnded) {
        res.write(
          `data: ${JSON.stringify({
            error: {
              message: error.message,
              type: "server_error",
              code: null,
            },
          })}\n\n`,
        );
        res.write("data: [DONE]\n\n");
        res.end();
      }
      resolve();
    });

    // Send the prompt
    provider.send(prompt, { model, sessionId }).catch((err) => {
      console.error("[Streaming] SDK send error:", err);
      if (!res.writableEnded) {
        res.status(500).json({
          error: {
            message: err.message,
            type: "server_error",
            code: null,
          },
        });
      }
      resolve();
    });
  });
}

/**
 * Handle non-streaming response
 */
async function handleNonStreamingResponse(
  res: Response,
  provider: SDKProvider,
  prompt: string,
  model: string,
  sessionId: string | undefined,
  requestId: string,
  conversationId: string,
): Promise<void> {
  return new Promise((resolve) => {
    // Handle session ID
    provider.on("session", (newSessionId: string) => {
      sessionManager.getOrCreate(conversationId, model);
      const mapping = sessionManager.get(conversationId);
      if (mapping) {
        mapping.claudeSessionId = newSessionId;
        sessionManager.save().catch((err) =>
          console.error("[Session] Save error:", err),
        );
      }
    });

    // Handle final result
    provider.on("result", (data) => {
      const modelName = normalizeModelName(data.model);

      // Update session
      if (data.sessionId) {
        const mapping = sessionManager.get(conversationId);
        if (mapping) {
          mapping.claudeSessionId = data.sessionId;
          mapping.lastUsedAt = Date.now();
          sessionManager.save().catch((err) =>
            console.error("[Session] Save error:", err),
          );
        } else {
          sessionManager.getOrCreate(conversationId, model);
          const newMapping = sessionManager.get(conversationId);
          if (newMapping) {
            newMapping.claudeSessionId = data.sessionId;
            sessionManager.save().catch((err) =>
              console.error("[Session] Save error:", err),
            );
          }
        }
      }

      res.json({
        id: `chatcmpl-${requestId}`,
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: modelName,
        choices: [
          {
            index: 0,
            message: {
              role: "assistant" as const,
              content: data.text,
            },
            finish_reason: "stop" as const,
          },
        ],
        usage: {
          prompt_tokens: data.usage.input_tokens,
          completion_tokens: data.usage.output_tokens,
          total_tokens: data.usage.input_tokens + data.usage.output_tokens,
        },
      });
      resolve();
    });

    // Handle errors
    provider.on("error", (error: Error) => {
      console.error("[NonStreaming] Error:", error.message);
      if (!res.headersSent) {
        res.status(500).json({
          error: {
            message: error.message,
            type: "server_error",
            code: null,
          },
        });
      }
      resolve();
    });

    // Send the prompt
    provider.send(prompt, { model, sessionId }).catch((error) => {
      if (!res.headersSent) {
        res.status(500).json({
          error: {
            message: error.message,
            type: "server_error",
            code: null,
          },
        });
      }
      resolve();
    });
  });
}

/**
 * Normalize Claude model names to a consistent format
 */
function normalizeModelName(model: string): string {
  if (model.includes("opus")) return "claude-opus-4";
  if (model.includes("sonnet")) return "claude-sonnet-4";
  if (model.includes("haiku")) return "claude-haiku-4";
  return model;
}

/**
 * Handle GET /v1/models
 */
export function handleModels(_req: Request, res: Response): void {
  res.json({
    object: "list",
    data: [
      {
        id: "claude-opus-4",
        object: "model",
        owned_by: "anthropic",
        created: Math.floor(Date.now() / 1000),
      },
      {
        id: "claude-sonnet-4",
        object: "model",
        owned_by: "anthropic",
        created: Math.floor(Date.now() / 1000),
      },
      {
        id: "claude-haiku-4",
        object: "model",
        owned_by: "anthropic",
        created: Math.floor(Date.now() / 1000),
      },
    ],
  });
}

/**
 * Handle GET /health
 */
export function handleHealth(_req: Request, res: Response): void {
  res.json({
    status: "ok",
    provider: "claude-agent-sdk",
    timestamp: new Date().toISOString(),
  });
}
