/**
 * Claude Agent SDK Provider
 *
 * Replaces subprocess-per-request architecture with the Claude Agent SDK.
 * Uses query() with session resumption for efficient multi-turn conversations.
 *
 * Key improvements over subprocess approach:
 * - No cold-start overhead per request (no process spawn)
 * - Native conversation context via session resumption
 * - Proper streaming through SDK's async generator
 * - No lossy prompt flattening — messages stay structured
 */

import { query } from "@anthropic-ai/claude-agent-sdk";
import type { SDKMessage } from "@anthropic-ai/claude-agent-sdk";
import { EventEmitter } from "events";

/** Model name to SDK model alias mapping — the SDK passes these to the CLI */
const SDK_MODEL_MAP: Record<string, string> = {
  opus: "opus",
  sonnet: "sonnet",
  haiku: "haiku",
};

export interface SDKProviderOptions {
  model: string; // "opus" | "sonnet" | "haiku" or full model ID
  sessionId?: string; // Resume existing session
  cwd?: string;
  timeout?: number;
  permissionMode?: "default" | "bypassPermissions";
}

export interface SDKProviderEvents {
  /** Streaming text delta */
  delta: (text: string) => void;
  /** Final result text */
  result: (data: {
    text: string;
    model: string;
    usage: { input_tokens: number; output_tokens: number };
    sessionId: string;
    costUsd: number;
  }) => void;
  /** Error occurred */
  error: (error: Error) => void;
  /** Session initialized — returns session ID for future resumption */
  session: (sessionId: string) => void;
}

/**
 * Resolve a short model alias to a full SDK model ID
 */
function resolveModel(model: string): string {
  return SDK_MODEL_MAP[model] || model;
}

export class SDKProvider extends EventEmitter {
  private abortController: AbortController | null = null;
  private isAborted = false;

  /**
   * Send a prompt through the SDK and stream the response.
   *
   * The prompt is the user's message text. For multi-turn conversations,
   * pass the sessionId from a previous call to resume the conversation.
   * The SDK handles conversation history internally via session files.
   */
  async send(prompt: string, options: SDKProviderOptions): Promise<void> {
    this.abortController = new AbortController();
    const model = resolveModel(options.model);
    const timeout = options.timeout || 900_000; // 15 min default

    // Set a timeout to abort the request
    const timeoutId = setTimeout(() => {
      if (!this.isAborted) {
        this.isAborted = true;
        this.abortController?.abort();
        this.emit("error", new Error(`Request timed out after ${timeout}ms`));
      }
    }, timeout);

    try {
      console.error(
        `[SDKProvider] Sending prompt (model=${model}, session=${options.sessionId || "new"}, len=${prompt.length})`
      );

      const q = query({
        prompt,
        options: {
          model,
          resume: options.sessionId,
          cwd: options.cwd || process.cwd(),
          maxTurns: 1, // Single turn — we're a completion proxy, not an agent
          permissionMode: options.permissionMode || "bypassPermissions",
          allowDangerouslySkipPermissions: true,
          includePartialMessages: true, // Enable streaming deltas
          persistSession: true, // Keep sessions for resumption
          abortController: this.abortController,
        },
      });

      let resultText = "";
      let resultModel = model;
      let resultUsage = { input_tokens: 0, output_tokens: 0 };
      let sessionId = options.sessionId || "";
      let costUsd = 0;

      for await (const message of q) {
        if (this.isAborted) break;

        switch (message.type) {
          case "system":
            // Init message contains session_id
            if ("session_id" in message && message.session_id) {
              sessionId = message.session_id as string;
              this.emit("session", sessionId);
              console.error(`[SDKProvider] Session: ${sessionId}`);
            }
            break;

          case "stream_event": {
            // Streaming delta — extract text from the event
            const event = (message as any).event;
            if (event?.type === "content_block_delta" && event.delta?.text) {
              this.emit("delta", event.delta.text);
            }
            break;
          }

          case "assistant": {
            // Full assistant message — extract model info
            const assistantMsg = message as any;
            if (assistantMsg.message?.model) {
              resultModel = assistantMsg.message.model;
            }
            if (assistantMsg.message?.usage) {
              resultUsage = {
                input_tokens: assistantMsg.message.usage.input_tokens || 0,
                output_tokens: assistantMsg.message.usage.output_tokens || 0,
              };
            }
            // Extract text from content blocks
            if (assistantMsg.message?.content) {
              const textBlocks = assistantMsg.message.content
                .filter((c: any) => c.type === "text")
                .map((c: any) => c.text);
              resultText = textBlocks.join("");
            }
            if (assistantMsg.session_id) {
              sessionId = assistantMsg.session_id;
            }
            break;
          }

          case "result": {
            // Final result message
            const resultMsg = message as any;
            if (resultMsg.result) {
              resultText = resultMsg.result;
            }
            if (resultMsg.session_id) {
              sessionId = resultMsg.session_id;
            }
            if (resultMsg.total_cost_usd !== undefined) {
              costUsd = resultMsg.total_cost_usd;
            }
            if (resultMsg.usage) {
              resultUsage = {
                input_tokens: resultMsg.usage.input_tokens || resultUsage.input_tokens,
                output_tokens: resultMsg.usage.output_tokens || resultUsage.output_tokens,
              };
            }
            break;
          }
        }
      }

      clearTimeout(timeoutId);

      if (!this.isAborted) {
        this.emit("result", {
          text: resultText,
          model: resultModel,
          usage: resultUsage,
          sessionId,
          costUsd,
        });
      }
    } catch (err) {
      clearTimeout(timeoutId);
      if (!this.isAborted) {
        const error = err instanceof Error ? err : new Error(String(err));
        console.error(`[SDKProvider] Error: ${error.message}`);
        this.emit("error", error);
      }
    }
  }

  /**
   * Abort the current request
   */
  abort(): void {
    if (!this.isAborted) {
      this.isAborted = true;
      this.abortController?.abort();
    }
  }
}
