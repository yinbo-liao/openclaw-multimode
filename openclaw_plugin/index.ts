/**
 * OpenClaw Skill Entry Point
 * Bridges TypeScript OpenClaw runtime to Python LangChain pipeline
 *
 * Hardening features:
 * - Path sanitization in TypeScript (defense-in-depth)
 * - Structured error responses with error codes
 * - SIGTERM handler for graceful Python bridge shutdown
 * - Configurable timeout and concurrent process limits
 * - Health check function
 */

import { spawn, ChildProcess } from 'child_process';
import { resolve } from 'path';

// === Types ===

interface SkillContext {
  text: string;
  files?: Array<{ path: string; name: string; size: number }>;
  userId: string;
  sessionId: string;
  config?: Record<string, any>;
}

interface SkillResult {
  text: string;
  attachments?: Array<{ path: string; type: string }>;
  error?: string;
}

interface HealthCheckResult {
  status: 'healthy' | 'degraded' | 'unhealthy';
  checks: Record<string, { status: string; error?: string }>;
  uptime_seconds: number;
}

// === Constants ===

const PYTHON_BRIDGE = resolve(__dirname, 'bridge.py');
const MAX_FILE_SIZE = 25 * 1024 * 1024; // 25MB
const ALLOWED_AUDIO = ['mp3', 'wav', 'm4a', 'webm', 'mp4', 'mpeg', 'mpga'];
const ALLOWED_IMAGE = ['png', 'jpg', 'jpeg', 'gif', 'webp'];
const MAX_CONCURRENT_PROCESSES = 4;
const DEFAULT_TIMEOUT_MS = 300000; // 5 minutes

// === Process Management ===

let activeProcesses = 0;
let shutdownRequested = false;

// SIGTERM handler for graceful shutdown
process.on('SIGTERM', () => {
  shutdownRequested = true;
  console.log('[openclaw-multimodal] SIGTERM received, shutting down...');
});

process.on('SIGINT', () => {
  shutdownRequested = true;
  console.log('[openclaw-multimodal] SIGINT received, shutting down...');
});

// === Path Sanitization ===

function sanitizeFilePath(filePath: string): string {
  /**Reject path traversal attempts before they reach Python.*/
  if (!filePath || filePath.trim().length === 0) {
    throw new Error('Empty file path');
  }

  // Null byte detection
  if (filePath.includes('\0')) {
    throw new Error('Null byte detected in file path');
  }

  // Control character detection (except common whitespace)
  for (let i = 0; i < filePath.length; i++) {
    const code = filePath.charCodeAt(i);
    if (code < 32 && !['\t', '\n', '\r'].includes(filePath[i])) {
      throw new Error(`Control character U+${code.toString(16).toUpperCase().padStart(4, '0')} detected in file path`);
    }
  }

  // Path traversal detection
  const parts = filePath.replace(/\\/g, '/').split('/');
  for (const part of parts) {
    if (part === '..') {
      throw new Error(`Path traversal detected: ${filePath}`);
    }
  }

  return filePath;
}

function validateSessionId(sessionId: string): string {
  /**Validate session ID format.*/
  if (!sessionId || sessionId.length > 64) {
    return 'default';
  }
  if (!/^[a-zA-Z0-9_-]+$/.test(sessionId)) {
    throw new Error('Session ID contains invalid characters');
  }
  return sessionId;
}

// === File Validation ===

function validateFiles(files: Array<{ path: string; name: string; size: number }>): void {
  for (const file of files) {
    // Size check
    if (file.size > MAX_FILE_SIZE) {
      throw new Error(`File ${file.name} exceeds ${MAX_FILE_SIZE / 1024 / 1024}MB limit`);
    }

    // Format check
    const ext = file.name.split('.').pop()?.toLowerCase();
    if (!ext || (!ALLOWED_AUDIO.includes(ext) && !ALLOWED_IMAGE.includes(ext))) {
      throw new Error(`Unsupported file format: .${ext}`);
    }

    // Path sanitization
    sanitizeFilePath(file.path);
  }
}

// === Command Parser ===

function parseCommand(text: string): { command: string; args: string[] } {
  const parts = text.trim().split(/\s+/);
  return {
    command: parts[0].replace(/^\//, '').toLowerCase(),
    args: parts.slice(1),
  };
}

// === Python Bridge ===

function runPythonBridge(args: Record<string, any>, timeoutMs: number = DEFAULT_TIMEOUT_MS): Promise<string> {
  /**Execute Python bridge script with JSON arguments.*/

  return new Promise((resolve, reject) => {
    // Check concurrency limit
    if (activeProcesses >= MAX_CONCURRENT_PROCESSES) {
      reject(new Error('Too many concurrent requests. Please try again.'));
      return;
    }

    if (shutdownRequested) {
      reject(new Error('Service is shutting down. Please try again.'));
      return;
    }

    activeProcesses++;

    const pythonProcess: ChildProcess = spawn('python', [PYTHON_BRIDGE], {
      env: {
        ...process.env,
        OPENCLAW_CONFIG: JSON.stringify(args.config || {}),
      },
      stdio: ['pipe', 'pipe', 'pipe'],
    });

    let stdout = '';
    let stderr = '';

    pythonProcess.stdin!.write(JSON.stringify(args));
    pythonProcess.stdin!.end();

    pythonProcess.stdout!.on('data', (data: Buffer) => {
      stdout += data.toString();
    });

    pythonProcess.stderr!.on('data', (data: Buffer) => {
      stderr += data.toString();
    });

    const timeout = setTimeout(() => {
      pythonProcess.kill('SIGTERM');
      activeProcesses--;
      reject(new Error(`Python bridge timeout after ${timeoutMs / 1000}s`));
    }, timeoutMs);

    pythonProcess.on('close', (code: number | null) => {
      clearTimeout(timeout);
      activeProcesses--;

      if (code !== 0) {
        reject(new Error(`Python bridge exited with code ${code}: ${stderr}`));
      } else {
        resolve(stdout.trim());
      }
    });

    pythonProcess.on('error', (err: Error) => {
      clearTimeout(timeout);
      activeProcesses--;
      reject(new Error(`Failed to spawn Python bridge: ${err.message}`));
    });
  });
}

// === Health Check ===

async function healthCheck(): Promise<HealthCheckResult> {
  /**Check if the Python bridge is responsive.*/
  try {
    const result = await runPythonBridge(
      {
        command: 'health',
        args: [],
        filePath: null,
        userId: 'system',
        sessionId: 'health',
        config: {},
      },
      30000 // 30s timeout for health checks
    );

    try {
      return JSON.parse(result);
    } catch {
      return {
        status: 'healthy',
        checks: { bridge: { status: 'healthy' } },
        uptime_seconds: process.uptime(),
      };
    }
  } catch (e: any) {
    return {
      status: 'unhealthy',
      checks: { bridge: { status: 'unhealthy', error: e.message } },
      uptime_seconds: process.uptime(),
    };
  }
}

// === Main Export ===

export default {
  async execute(context: SkillContext): Promise<SkillResult> {
    try {
      const { text, files, userId, sessionId, config } = context;
      const { command, args } = parseCommand(text);

      // Validate files before passing to Python
      if (files && files.length > 0) {
        validateFiles(files);
      }

      // Validate session ID
      const safeSessionId = validateSessionId(sessionId || 'default');

      const bridgeArgs = {
        command,
        args,
        filePath: files?.[0]?.path || null,
        userId: userId || 'unknown',
        sessionId: safeSessionId,
        config: {
          whisperMode: config?.whisperMode || 'api',
          ocrProvider: config?.ocrProvider || 'paddleocr',
          paddleocrLang: config?.paddleocrLang || 'ch',
          paddleocrUseGpu: config?.paddleocrUseGpu || false,
          openaiApiKey: config?.openaiApiKey || process.env.OPENAI_API_KEY,
        },
      };

      const result = await runPythonBridge(bridgeArgs, config?.timeout || DEFAULT_TIMEOUT_MS);

      let parsed: any;
      try {
        parsed = JSON.parse(result);
      } catch {
        parsed = { text: result };
      }

      return {
        text: parsed.text || parsed.final_output || result,
        attachments: parsed.attachments,
        error: parsed.error,
      };

    } catch (error: any) {
      return {
        text: '',
        error: `Skill execution failed: ${error.message}`,
      };
    }
  },

  getHelp(): string {
    return `
OpenClawAI Multimodal Processor (PaddleOCR Integrated)

Commands:
  /transcribe [audio_file] [language?]  -- Convert audio to text
  /ocr [image_file] [provider?] [lang?] -- Extract text from images
  /summary [date?] [format?]            -- Summarize daily conversations

OCR Providers:
  paddleocr  -- Local PaddleOCR (fast, private, default)
  gpt4o      -- GPT-4o Vision (complex layouts)
  tesseract  -- Lightweight fallback

Examples:
  /transcribe meeting.mp3
  /transcribe interview.wav en
  /ocr document.png
  /ocr scan.jpg paddleocr ch
  /ocr menu.jpg paddleocr en
  /summary
  /summary 2024-06-01 markdown

Environment:
  OPENAI_API_KEY     -- Required for Whisper API, GPT-4o fallback, and summary
  PADDLEOCR_LANG     -- OCR language (ch, en, japan, korean, chinese_cht)
  PADDLEOCR_USE_GPU  -- Enable GPU acceleration (true/false)
    `.trim();
  },

  healthCheck,
};
