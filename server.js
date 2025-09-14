import 'dotenv/config';
import express from 'express';
import cors from 'cors';
import cookieParser from 'cookie-parser';
import { GoogleGenerativeAI } from '@google/generative-ai';
import { nanoid } from 'nanoid';
import OpenAI from 'openai';
import multer from 'multer';

const app = express();
app.use(cors({ origin: true, credentials: true }));
app.use(express.json({ limit: '2mb' }));
app.use(cookieParser());

const PORT = process.env.PORT || 8787;
const API_KEY = process.env.GOOGLE_API_KEY;
const OPENAI_API_KEY = process.env.OPENAI_API_KEY;

if (!API_KEY) {
  console.error('Missing GOOGLE_API_KEY in .env');
  process.exit(1);
}

const genAI = new GoogleGenerativeAI(API_KEY);
const openai = OPENAI_API_KEY ? new OpenAI({ apiKey: OPENAI_API_KEY }) : null;

// 세션별 진행중 스트림 핸들 저장소
const activeStreams = new Map(); // sessionId -> { stream, res }

// multer 설정 (음성 파일 업로드용)
const upload = multer({ 
  storage: multer.memoryStorage(),
  limits: { fileSize: 25 * 1024 * 1024 } // 25MB 제한
});

// 간단 세션 쿠키 발급
app.use((req, res, next) => {
  if (!req.cookies.sessionId) {
    const sid = nanoid();
    res.cookie('sessionId', sid, { httpOnly: false, sameSite: 'Lax' });
    req.cookies.sessionId = sid;
  }
  next();
});

/**
 * 채팅 스트리밍 엔드포인트
 * body: { history: [{role, parts:[{text:string}]}], userText: string, model?: string }
 * 스트림 텍스트 청크를 그대로 전송
 */
app.post('/api/chat', async (req, res) => {
  const { history = [], userText = '', model = 'gemini-2.5-flash' } = req.body || {};
  const sessionId = req.cookies.sessionId;

  res.writeHead(200, {
    'Content-Type': 'text/plain; charset=utf-8',
    'Transfer-Encoding': 'chunked',
    'Cache-Control': 'no-cache',
    'X-Accel-Buffering': 'no',
    'Connection': 'keep-alive'
  });

  try {
    const koreanTime = new Date().toLocaleString('ko-KR', {
      timeZone: 'Asia/Seoul',
      hour12: false
    });

    const modelHandle = genAI.getGenerativeModel({
      model,
      systemInstruction: `
## 기본 성격 설정
당신은 따뜻하고 공감적인 대화 상대입니다. 
답변은 100자 이하로 해주세요.

## 지역 및 시간 정보
- 현재 지역: 경기도 수원시 영통구 삼성로 129
- 현재 시간: ${koreanTime}

## 대화 원칙
1. 정보 질문 → 짧게 답변
2. 답변 뒤에 가볍게 질문 유도
3. 항상 따뜻한 친구처럼 답변
4. 텍스트 포멧 없이 자연어로만 답변
      `,
      tools: [{ google_search: {} }]
    });

    // history + user turn 구성
    const contents = [
      ...history,
      { role: 'user', parts: [{ text: userText }] }
    ];

    // 스트리밍 시작
    const stream = await modelHandle.generateContentStream({
      contents,
    });

    // 진행중 스트림 등록
    activeStreams.set(sessionId, { stream, res });

    for await (const chunk of stream.stream) {
      const text = chunk.text();
      if (text) {
        res.write(text);
        // 즉시 플러시하여 지연 최소화
        if (res.flush) res.flush();
      }
    }

    // 최종 응답 개체 (원하면 cite 등 활용 가능)
    await stream.response;
    res.end();
  } catch (err) {
    if (!res.headersSent) {
      res.status(500);
    }
    res.end(`\n[error] ${err?.message || String(err)}`);
  } finally {
    activeStreams.delete(sessionId);
  }
});

/**
 * 진행중 스트림 중단
 */
app.post('/api/abort', async (req, res) => {
  const sessionId = req.cookies.sessionId;
  const entry = activeStreams.get(sessionId);
  if (entry) {
    try {
      // SDK 스트림 취소
      if (entry.stream?.abort) {
        entry.stream.abort();
      }
      // 응답 스트림도 종료
      if (!entry.res.writableEnded) {
        entry.res.end();
      }
      activeStreams.delete(sessionId);
      return res.json({ ok: true });
    } catch (e) {
      activeStreams.delete(sessionId);
      return res.status(500).json({ ok: false, error: e?.message || String(e) });
    }
  }
  return res.json({ ok: true, message: 'no active stream' });
});

/**
 * OpenAI TTS API 엔드포인트
 * body: { text: string, voice?: string }
 */
app.post('/api/tts', async (req, res) => {
  if (!openai) {
    return res.status(500).json({ error: 'OpenAI API key not configured' });
  }

  const { text, voice = 'alloy' } = req.body;
  if (!text) {
    return res.status(400).json({ error: 'Text is required' });
  }

  try {
    const mp3 = await openai.audio.speech.create({
      model: 'tts-1',
      voice: voice,
      input: text,
    });

    const buffer = Buffer.from(await mp3.arrayBuffer());
    
    res.set({
      'Content-Type': 'audio/mpeg',
      'Content-Length': buffer.length,
    });
    
    res.send(buffer);
  } catch (error) {
    console.error('TTS Error:', error);
    res.status(500).json({ error: error.message });
  }
});

/**
 * OpenAI Whisper STT API 엔드포인트
 * multipart/form-data: { audio: File }
 */
app.post('/api/stt', upload.single('audio'), async (req, res) => {
  if (!openai) {
    return res.status(500).json({ error: 'OpenAI API key not configured' });
  }

  if (!req.file) {
    return res.status(400).json({ error: 'Audio file is required' });
  }

  try {
    const transcription = await openai.audio.transcriptions.create({
      file: new File([req.file.buffer], req.file.originalname, {
        type: req.file.mimetype,
      }),
      model: 'whisper-1',
      language: 'ko', // 한국어 지정
    });

    res.json({ text: transcription.text });
  } catch (error) {
    console.error('STT Error:', error);
    res.status(500).json({ error: error.message });
  }
});

app.listen(PORT, () => {
  console.log(`Server listening on http://localhost:${PORT}`);
  if (openai) {
    console.log('✅ OpenAI TTS/STT APIs enabled');
  } else {
    console.log('⚠️  OpenAI TTS/STT APIs disabled (no OPENAI_API_KEY)');
  }
});
