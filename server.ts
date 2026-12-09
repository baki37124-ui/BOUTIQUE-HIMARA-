import 'dotenv/config';
import crypto from 'crypto';
import express from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import JSZip from 'jszip';
import { GoogleGenAI, ThinkingLevel, Type, type Content, type Part } from '@google/genai';
import {
  MR_KWITI_PROMPT_INNOVATION,
  MR_KWITI_PROMPT_MESSAGERIE,
  MR_KWITI_PROMPT_SUPPORT,
  MR_KWITI_ROUTES,
  MR_KWITI_TARIFS_DELAIS_SOURCE,
  type KwitiTargetRoute,
} from './src/data/mrKwitiPrompts.ts';
import {
  buildAgentSystemInstruction,
  HIMARA_BUILT_IN_AGENTS,
  HIMARA_MASTER_KNOWLEDGE,
} from './src/data/himaraAiKnowledge.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const DATA_DIR = path.resolve(__dirname, '.data');
const ORDERS_FILE = path.resolve(DATA_DIR, 'himara-orders.json');
const CATALOG_FILE = path.resolve(DATA_DIR, 'himara-catalog.json');
const ADMIN_AUTH_FILE = path.resolve(DATA_DIR, 'admin-auth.json');
const ORDER_HMAC_FILE = path.resolve(DATA_DIR, 'order-signing.key');

const FIREBASE_PROJECT_ID = 'gen-lang-client-0188159784';
const AUTHORIZED_ADMIN_EMAIL = 'himaragroup01@gmail.com';

const KWITI_MODEL = 'gemini-4-hydrogen';
const FALLBACK_MODEL = 'gemini-3.1-flash-lite';

interface ChatTurnInput {
  sender: 'user' | 'kwiti';
  text: string;
}

export interface KwitiAttachmentInput {
  name: string;
  mimeType: string;
  sizeBytes?: number;
  base64Data: string;
}

interface KwitiRequestBody {
  message?: string;
  history?: ChatTurnInput[];
  mode?: 'auto' | KwitiTargetRoute;
  canal?: string;
  langue?: string;
  profil?: string;
  storeContextSummary?: string;
  attachments?: KwitiAttachmentInput[];
}

interface UnifiedAgentRequestBody {
  agentId?: string;
  agentName?: string;
  agentRole?: string;
  adminDirective?: string;
  message?: string;
  history?: { sender: 'user' | 'assistant' | string; text: string }[];
  langue?: string;
  storeContextSummary?: string;
  attachments?: KwitiAttachmentInput[];
}

interface CreateShopAiRequestBody {
  prompt?: string;
  agentId?: string;
  ownerName?: string;
  email?: string;
  phone?: string;
  country?: string;
  language?: string;
  storeContextSummary?: string;
}

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    const err = new Error(
      "La clé GEMINI_API_KEY n'est pas configurée. Veuillez l'ajouter dans le panneau Settings > Secrets."
    ) as Error & { statusCode?: number; code?: string };
    err.statusCode = 503;
    err.code = 'MISSING_API_KEY';
    throw err;
  }

  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function getPromptForRoute(route: KwitiTargetRoute): { title: string; systemPrompt: string } {
  if (route === 'messagerie') {
    return {
      title: 'Mr Kwiti Messagerie',
      systemPrompt: `${MR_KWITI_PROMPT_MESSAGERIE}\n\n${MR_KWITI_TARIFS_DELAIS_SOURCE}`,
    };
  }
  if (route === 'innovation') {
    return {
      title: 'Mr Kwiti Innovation',
      systemPrompt: `${MR_KWITI_PROMPT_INNOVATION}\n\n${MR_KWITI_TARIFS_DELAIS_SOURCE}`,
    };
  }
  return {
    title: 'Mr Kwiti Assistance clientèle',
    systemPrompt: `${MR_KWITI_PROMPT_SUPPORT}\n\n${MR_KWITI_TARIFS_DELAIS_SOURCE}`,
  };
}

function isTransientError(err: unknown): boolean {
  const anyErr = err as { statusCode?: number; status?: number; message?: string };
  const msg = (anyErr?.message || '').toLowerCase();
  return (
    anyErr?.status === 503 ||
    anyErr?.statusCode === 503 ||
    msg.includes('"code":503') ||
    msg.includes('unavailable') ||
    msg.includes('high demand')
  );
}

async function callWithTransientRetry<T>(fn: () => Promise<T>, maxAttempts = 2): Promise<T> {
  let lastError: unknown;
  for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
    try {
      return await fn();
    } catch (err) {
      lastError = err;
      if (!isTransientError(err) || attempt === maxAttempts) {
        throw err;
      }
      await new Promise((resolve) => setTimeout(resolve, 450 * attempt));
    }
  }
  throw lastError;
}

async function generateContentWithModelFailover(
  ai: GoogleGenAI,
  params: Omit<Parameters<GoogleGenAI['models']['generateContent']>[0], 'model'>
) {
  try {
    const response = await callWithTransientRetry(
      () => ai.models.generateContent({ ...params, model: KWITI_MODEL }),
      2
    );
    return { response, usedModel: KWITI_MODEL };
  } catch (err) {
    if (!isTransientError(err)) throw err;
    const response = await callWithTransientRetry(
      () => ai.models.generateContent({ ...params, model: FALLBACK_MODEL }),
      2
    );
    return { response, usedModel: FALLBACK_MODEL };
  }
}

function decodeXmlEntities(xml: string): string {
  return xml
    .replace(/<\/w:p>/g, '\n')
    .replace(/<\/w:tr>/g, '\n')
    .replace(/<\/w:tc>/g, ' | ')
    .replace(/<w:tab\/>/g, ' ')
    .replace(/<w:br[^>]*\/>/g, '\n')
    .replace(/<[^>]+>/g, '')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'")
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

function extractReadableStringsFromBinary(buf: Buffer, maxChars = 8000): string {
  const utf = buf.toString('utf8');
  const matches = utf.match(/[\p{L}\p{N}\s.,;:!?'"()\-_/+@€$%]{6,}/gu) ?? [];
  const joined = matches
    .filter((s) => !/^[\s\d]+$/.test(s))
    .slice(0, 180)
    .join('\n')
    .trim();
  return joined.slice(0, maxChars);
}

const TEXT_EXTENSIONS = new Set([
  '.txt',
  '.md',
  '.csv',
  '.json',
  '.xml',
  '.html',
  '.htm',
  '.css',
  '.scss',
  '.js',
  '.mjs',
  '.cjs',
  '.ts',
  '.tsx',
  '.jsx',
  '.py',
  '.php',
  '.sql',
  '.yml',
  '.yaml',
  '.toml',
  '.ini',
  '.env',
  '.svg',
  '.log',
]);

async function buildAttachmentParts(attachments: KwitiAttachmentInput[]): Promise<Part[]> {
  const parts: Part[] = [];

  for (const att of attachments.slice(0, 4)) {
    const rawName = (att.name || 'fichier').trim();
    const ext = path.extname(rawName).toLowerCase();
    const mime = (att.mimeType || '').toLowerCase();
    const cleanBase64 = (att.base64Data || '').replace(/^data:[^;]+;base64,/i, '');
    if (!cleanBase64) continue;

    const buffer = Buffer.from(cleanBase64, 'base64');

    // 1. Native Multimodal Images (JPG, PNG, WEBP, GIF)
    if (
      mime.startsWith('image/') ||
      ['.jpg', '.jpeg', '.png', '.webp', '.gif'].includes(ext)
    ) {
      const normalizedMime = mime.startsWith('image/')
        ? mime
        : ext === '.png'
          ? 'image/png'
          : ext === '.webp'
            ? 'image/webp'
            : ext === '.gif'
              ? 'image/gif'
              : 'image/jpeg';
      parts.push({
        text: `\n[Image importée par le client : ${rawName} (${Math.round(buffer.length / 1024)} Ko)]`,
      });
      parts.push({
        inlineData: {
          mimeType: normalizedMime,
          data: cleanBase64,
        },
      });
      continue;
    }

    // 2. Native Multimodal PDF
    if (mime === 'application/pdf' || ext === '.pdf') {
      parts.push({
        text: `\n[Document PDF importé par le client : ${rawName} (${Math.round(buffer.length / 1024)} Ko)]`,
      });
      parts.push({
        inlineData: {
          mimeType: 'application/pdf',
          data: cleanBase64,
        },
      });
      continue;
    }

    // 3. Word (.docx), Excel (.xlsx), PowerPoint (.pptx), OpenDocument (.odt) via JSZip
    if (
      ext === '.docx' ||
      ext === '.xlsx' ||
      ext === '.pptx' ||
      ext === '.odt' ||
      mime.includes('wordprocessingml') ||
      mime.includes('spreadsheetml') ||
      mime.includes('presentationml') ||
      mime.includes('opendocument')
    ) {
      try {
        const zip = await JSZip.loadAsync(buffer);
        const xmlTargets = Object.keys(zip.files).filter((f) =>
          /^(word\/document\.xml|word\/header\d*\.xml|word\/footer\d*\.xml|content\.xml|xl\/sharedStrings\.xml|ppt\/slides\/slide\d+\.xml)$/i.test(
            f
          )
        );
        const extractedChunks: string[] = [];
        for (const target of xmlTargets.slice(0, 12)) {
          const xml = await zip.files[target].async('text');
          const clean = decodeXmlEntities(xml);
          if (clean) extractedChunks.push(clean);
        }
        const combined = extractedChunks.join('\n\n').slice(0, 16000);
        parts.push({
          text: `\n[Contenu extrait du document « ${rawName} »]\n${combined || '(Document vide ou sans texte extractible)'}`,
        });
      } catch {
        const fallback = extractReadableStringsFromBinary(buffer, 6000);
        parts.push({
          text: `\n[Document Office importé « ${rawName} » (${Math.round(buffer.length / 1024)} Ko)]\n${fallback || 'Impossible de décoder la structure XML interne.'}`,
        });
      }
      continue;
    }

    // 4. ZIP Archives (.zip) -> inspect tree + key source/config/doc files
    if (ext === '.zip' || mime === 'application/zip' || mime === 'application/x-zip-compressed') {
      try {
        const zip = await JSZip.loadAsync(buffer);
        const entries = Object.values(zip.files)
          .filter((entry) => !entry.dir && !entry.name.startsWith('__MACOSX/'))
          .slice(0, 90);
        const treeList = entries.map((e) => `- ${e.name}`).join('\n');

        const priorityFiles = entries
          .filter((e) => TEXT_EXTENSIONS.has(path.extname(e.name).toLowerCase()))
          .sort((a, b) => {
            const score = (n: string) =>
              /package\.json|readme|index\.html|tsconfig|app\./i.test(n) ? 0 : 1;
            return score(a.name) - score(b.name);
          })
          .slice(0, 8);

        const snippets: string[] = [];
        let budget = 14000;
        for (const fileEntry of priorityFiles) {
          if (budget <= 0) break;
          try {
            const content = (await fileEntry.async('text')).slice(0, Math.min(3500, budget));
            snippets.push(`--- ${fileEntry.name} ---\n${content}`);
            budget -= content.length;
          } catch {
            // skip unreadable entry
          }
        }

        parts.push({
          text: `\n[Archive ZIP importée : ${rawName} (${entries.length} fichiers inspectés)]\nArborescence :\n${treeList || '(archive vide)'}\n\nExtraits clés :\n${snippets.join('\n\n')}`,
        });
      } catch {
        parts.push({
          text: `\n[Archive ZIP importée « ${rawName} » (${Math.round(buffer.length / 1024)} Ko) — archive chiffrée ou corrompue, impossible de décompresser.]`,
        });
      }
      continue;
    }

    // 5. Plain text, code, JSON, CSV, HTML, Markdown, SVG
    if (mime.startsWith('text/') || mime === 'application/json' || TEXT_EXTENSIONS.has(ext)) {
      const txt = buffer.toString('utf8').slice(0, 16000);
      parts.push({
        text: `\n[Contenu du fichier « ${rawName} »]\n${txt}`,
      });
      continue;
    }

    // 6. Legacy .doc or other binary files
    const extracted = extractReadableStringsFromBinary(buffer, 6000);
    parts.push({
      text: `\n[Fichier importé « ${rawName} » (${mime || ext || 'binaire'}, ${Math.round(buffer.length / 1024)} Ko)]\n${
        extracted
          ? `Texte brut repéré :\n${extracted}`
          : 'Format binaire non textuel (indique au client que pour une analyse approfondie d’un ancien .doc, un export en .docx ou .pdf est idéal).'
      }`,
    });
  }

  return parts;
}

function quickMatchKwitiRoute(message: string): { targetRoute: KwitiTargetRoute; reason: string } | null {
  const m = message.toLowerCase();
  if (
    /\b(rédige|redige|écris|ecris|brouillon|e-?mail|mail|courrier|relance|communiqué|communique|offre d'emploi|post tiktok|message whatsapp)\b/i.test(
      m
    )
  ) {
    return {
      targetRoute: 'messagerie',
      reason: 'Routage instantané vers Mr Kwiti Messagerie (rédaction / communication).',
    };
  }
  if (
    /\b(site web|boutique en ligne|nom de domaine|\.cd\b|\.com\b|hébergement|hebergement|cloudflare|dns|ssl|logo|maquette|cahier des charges|devis|pwa|automatis)\b/i.test(
      m
    )
  ) {
    return {
      targetRoute: 'innovation',
      reason: 'Routage instantané vers Mr Kwiti Innovation (projet numérique).',
    };
  }
  if (
    /\b(m-?pesa|airtel|illicocash|rawbank|paiement|payé|paye|débité|debite|bloqué|bloque|remboursement|arnaque|pirat|erreur|introuvable|apk|mot de passe|nafutaki|komande|problème|probleme)\b/i.test(
      m
    )
  ) {
    return {
      targetRoute: 'support',
      reason: 'Routage instantané vers Mr Kwiti Assistance clientèle.',
    };
  }
  return null;
}

async function classifyKwitiRoute(
  ai: GoogleGenAI,
  message: string,
  history: ChatTurnInput[]
): Promise<{ targetRoute: KwitiTargetRoute; reason: string }> {
  const recentContext = history
    .slice(-4)
    .map((h) => `${h.sender === 'user' ? 'Client' : 'Mr Kwiti'}: ${h.text}`)
    .join('\n');

  const classifierPrompt = [
    'Tu es le routeur intelligent de Himara Group.',
    'Classe la demande vers une des trois routes exactes :',
    '- "support" : plainte, problème technique, paiement bloqué/débité, compte bloqué, retard, arnaque, litige, question sur une commande ou fonctionnement.',
    '- "messagerie" : demande de rédaction, réponse, relance client/vendeur, e-mail officiel, message WhatsApp, SMS, post réseaux sociaux, communiqué, offre d’emploi.',
    '- "innovation" : idée ou devis de site web, boutique en ligne, nom de domaine (.cd/.com), hébergement (Cloudflare Pages/serveur), e-mail pro, PWA, logo, SEO, automatisation, analyse de fichier.',
    recentContext ? `Historique récent :\n${recentContext}` : '',
    `Nouveau message :\n${message}`,
  ]
    .filter(Boolean)
    .join('\n\n');

  const { response: result } = await generateContentWithModelFailover(ai, {
    contents: classifierPrompt,
    config: {
      thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
      responseMimeType: 'application/json',
      responseSchema: {
        type: Type.OBJECT,
        properties: {
          targetRoute: {
            type: Type.STRING,
            description: 'Must be exactly one of: support, messagerie, innovation',
          },
          reason: {
            type: Type.STRING,
            description: 'Courte justification en français (max 15 mots)',
          },
        },
        required: ['targetRoute', 'reason'],
      },
    },
  });

  try {
    const parsed = JSON.parse((result.text ?? '{}').trim()) as {
      targetRoute?: string;
      reason?: string;
    };
    const raw = (parsed.targetRoute ?? '').toLowerCase().trim();
    if (raw === 'messagerie' || raw === 'innovation' || raw === 'support') {
      return {
        targetRoute: raw,
        reason: parsed.reason?.trim() || 'Routage automatique selon l’intention du message.',
      };
    }
  } catch {
    // Fallback to support below if JSON parsing fails
  }

  return {
    targetRoute: 'support',
    reason: 'Orienté par défaut vers Mr Kwiti Assistance clientèle.',
  };
}

async function runKwitiRoute(
  forcedRoute: 'auto' | KwitiTargetRoute,
  body: KwitiRequestBody
) {
  const attachments = Array.isArray(body.attachments) ? body.attachments : [];
  const rawMessage = (body.message ?? '').trim();
  const message =
    rawMessage ||
    (attachments.length > 0
      ? 'Analyse les fichiers importés et propose un diagnostic complet et des recommandations concrètes.'
      : '');

  if (!message) {
    const err = new Error('Le message ne peut pas être vide.') as Error & { statusCode?: number };
    err.statusCode = 400;
    throw err;
  }

  const ai = getGeminiClient();
  const history = Array.isArray(body.history) ? body.history.slice(-10) : [];

  let targetRoute: KwitiTargetRoute;
  let routingReason: string;

  if (forcedRoute !== 'auto') {
    targetRoute = forcedRoute;
    routingReason = `Route sélectionnée directement : ${forcedRoute}.`;
  } else if (attachments.length > 0) {
    targetRoute = 'innovation';
    routingReason = 'Fichier(s) importé(s) : orienté directement vers Mr Kwiti Innovation.';
  } else {
    const quick = quickMatchKwitiRoute(message);
    if (quick) {
      targetRoute = quick.targetRoute;
      routingReason = quick.reason;
    } else {
      const classified = await classifyKwitiRoute(ai, message, history);
      targetRoute = classified.targetRoute;
      routingReason = classified.reason;
    }
  }

  const { title, systemPrompt } = getPromptForRoute(targetRoute);

  const metaHints = [
    body.canal ? `Canal : ${body.canal}` : '',
    body.langue && body.langue !== 'Auto' ? `Langue souhaitée : ${body.langue}` : '',
    body.profil ? `Profil interlocuteur : ${body.profil}` : '',
    body.storeContextSummary ? `Contexte site en direct : ${body.storeContextSummary}` : '',
  ]
    .filter(Boolean)
    .join(' | ');

  const contents: Content[] = history.map((turn) => ({
    role: turn.sender === 'kwiti' ? 'model' : 'user',
    parts: [{ text: turn.text }],
  }));

  const userParts: Part[] = [
    { text: metaHints ? `[${metaHints}]\n${message}` : message },
    ...(attachments.length > 0 ? await buildAttachmentParts(attachments) : []),
  ];

  contents.push({
    role: 'user',
    parts: userParts,
  });

  const thinkingLevel =
    targetRoute === 'innovation' || attachments.length > 0
      ? ThinkingLevel.MEDIUM
      : ThinkingLevel.LOW;

  const { response, usedModel } = await generateContentWithModelFailover(ai, {
    contents,
    config: {
      systemInstruction: systemPrompt,
      thinkingConfig: { thinkingLevel },
    },
  });

  const reply = (response.text ?? '').trim();
  if (!reply) {
    throw new Error('Réponse vide reçue du modèle Mr Kwiti.');
  }

  return {
    targetRoute,
    routeTitle: title,
    routingReason,
    reply,
    model: usedModel,
  };
}

function formatApiError(err: unknown): { status: number; message: string; code: string } {
  const anyErr = err as { statusCode?: number; status?: number; code?: string; message?: string };
  const msg = anyErr?.message || 'Erreur lors de la communication avec Mr Kwiti.';
  const lower = msg.toLowerCase();

  if (anyErr?.code === 'MISSING_API_KEY') {
    return { status: 503, message: msg, code: 'MISSING_API_KEY' };
  }
  if (lower.includes('api_key_invalid') || lower.includes('permission_denied') || anyErr?.status === 403) {
    return {
      status: 403,
      message:
        'Clé GEMINI_API_KEY invalide ou non autorisée. Vérifiez votre clé dans Settings > Secrets.',
      code: 'API_KEY_INVALID',
    };
  }
  if (lower.includes('resource_exhausted') || anyErr?.status === 429) {
    return {
      status: 429,
      message:
        'Quota API temporairement atteint. Vérifiez votre quota ou sélectionnez une clé active dans Settings > Secrets.',
      code: 'RESOURCE_EXHAUSTED',
    };
  }
  if (
    anyErr?.status === 503 ||
    anyErr?.statusCode === 503 ||
    lower.includes('"code":503') ||
    lower.includes('high demand') ||
    lower.includes('unavailable')
  ) {
    return {
      status: 503,
      message:
        'Le service Mr Kwiti connaît une forte affluence momentanée. Veuillez réessayer dans quelques secondes ou contacter WhatsApp (+243 98 010 1075).',
      code: 'KWITI_TEMPORARY_UNAVAILABLE',
    };
  }
  return {
    status: anyErr?.statusCode || anyErr?.status || 500,
    message: msg,
    code: anyErr?.code || 'KWITI_API_ERROR',
  };
}

type ServerOrderStatus =
  | 'Confirmée (Gratuit)'
  | 'En attente de transfert'
  | 'Preuve soumise · En vérification admin'
  | 'Payée & Confirmée'
  | 'Refusée';

interface ServerOrderItem {
  itemId: string;
  title: string;
  branch: string;
  quantity: number;
  priceUsd: number;
  downloadLabel: string;
}

interface ServerOrderRecord {
  id: string;
  date: string;
  buyerName: string;
  buyerEmail?: string;
  buyerContact?: string;
  paymentMethodId: string;
  paymentMethod: string;
  beneficiary: string;
  items: ServerOrderItem[];
  totalUsd: number;
  status: ServerOrderStatus;
  gatewayMode: 'instant_free' | 'gateway_redirect' | 'manual_transfer_verification';
  gatewayProvider: string;
  gatewaySessionId?: string;
  transactionRef?: string;
  adminNote?: string;
  updatedAt: string;
}

const adminSessions = new Map<string, { actor: string; expiresAt: number }>();
let cachedFirebaseCerts: { certs: Record<string, string>; expiresAt: number } | null = null;

function ensureDataDir() {
  if (!fs.existsSync(DATA_DIR)) {
    fs.mkdirSync(DATA_DIR, { recursive: true, mode: 0o700 });
  }
}

function getOrderHmacSecret(): string {
  const envSecret = (process.env.HIMARA_ORDER_HMAC_SECRET ?? '').trim();
  if (envSecret.length >= 16) return envSecret;
  ensureDataDir();
  if (fs.existsSync(ORDER_HMAC_FILE)) {
    const existing = fs.readFileSync(ORDER_HMAC_FILE, 'utf8').trim();
    if (existing.length >= 32) return existing;
  }
  const generated = crypto.randomBytes(32).toString('hex');
  fs.writeFileSync(ORDER_HMAC_FILE, generated, { mode: 0o600 });
  return generated;
}

function computeOrderToken(orderId: string): string {
  return crypto.createHmac('sha256', getOrderHmacSecret()).update(orderId).digest('hex');
}

function verifyOrderToken(orderId: string, suppliedToken: string): boolean {
  const clean = (suppliedToken ?? '').trim();
  if (!clean) return false;
  const expected = computeOrderToken(orderId);
  const a = Buffer.from(expected, 'utf8');
  const b = Buffer.from(clean, 'utf8');
  if (a.length !== b.length) return false;
  return crypto.timingSafeEqual(a, b);
}

function readOrders(): ServerOrderRecord[] {
  try {
    if (!fs.existsSync(ORDERS_FILE)) return [];
    const raw = fs.readFileSync(ORDERS_FILE, 'utf8');
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as ServerOrderRecord[]) : [];
  } catch {
    return [];
  }
}

function writeOrders(orders: ServerOrderRecord[]) {
  ensureDataDir();
  fs.writeFileSync(ORDERS_FILE, JSON.stringify(orders.slice(0, 500), null, 2), { mode: 0o600 });
}

interface ServerCatalogStore {
  items: Record<string, unknown>[];
  sellerShops: Record<string, unknown>[];
  jobOffers: Record<string, unknown>[];
}

function readServerCatalog(): ServerCatalogStore {
  try {
    if (!fs.existsSync(CATALOG_FILE)) {
      return { items: [], sellerShops: [], jobOffers: [] };
    }
    const parsed = JSON.parse(fs.readFileSync(CATALOG_FILE, 'utf8')) as Partial<ServerCatalogStore>;
    return {
      items: Array.isArray(parsed.items) ? parsed.items : [],
      sellerShops: Array.isArray(parsed.sellerShops) ? parsed.sellerShops : [],
      jobOffers: Array.isArray(parsed.jobOffers) ? parsed.jobOffers : [],
    };
  } catch {
    return { items: [], sellerShops: [], jobOffers: [] };
  }
}

function writeServerCatalog(store: ServerCatalogStore) {
  ensureDataDir();
  fs.writeFileSync(
    CATALOG_FILE,
    JSON.stringify(
      {
        items: store.items.slice(0, 300),
        sellerShops: store.sellerShops.slice(0, 200),
        jobOffers: store.jobOffers.slice(0, 200),
      },
      null,
      2
    ),
    { mode: 0o600 }
  );
}

function readStoredAdminAuth(): { salt: string; hash: string } | null {
  try {
    if (!fs.existsSync(ADMIN_AUTH_FILE)) return null;
    const parsed = JSON.parse(fs.readFileSync(ADMIN_AUTH_FILE, 'utf8')) as {
      salt?: string;
      hash?: string;
    };
    if (typeof parsed.salt === 'string' && typeof parsed.hash === 'string') {
      return { salt: parsed.salt, hash: parsed.hash };
    }
  } catch {
    // Ignore malformed auth file
  }
  return null;
}

function verifyScryptPassword(passcode: string, salt: string, storedHex: string): boolean {
  const derived = crypto.scryptSync(passcode, salt, 64);
  const expected = Buffer.from(storedHex, 'hex');
  if (derived.length !== expected.length) return false;
  return crypto.timingSafeEqual(derived, expected);
}

function timingSafeStringEqual(a: string, b: string): boolean {
  const hashA = crypto.createHash('sha256').update(a).digest();
  const hashB = crypto.createHash('sha256').update(b).digest();
  return crypto.timingSafeEqual(hashA, hashB);
}

function isPasscodeConfigured(): boolean {
  return Boolean((process.env.HIMARA_ADMIN_PASSCODE ?? '').trim() || readStoredAdminAuth());
}

function mintAdminSession(actor: string): string {
  const token = crypto.randomBytes(32).toString('hex');
  adminSessions.set(token, {
    actor,
    expiresAt: Date.now() + 12 * 60 * 60 * 1000,
  });
  return token;
}

function decodeBase64Url(segment: string): Buffer {
  const padded = segment.replace(/-/g, '+').replace(/_/g, '/') + '==='.slice((segment.length + 3) % 4);
  return Buffer.from(padded, 'base64');
}

async function getFirebasePublicCerts(): Promise<Record<string, string>> {
  if (cachedFirebaseCerts && Date.now() < cachedFirebaseCerts.expiresAt) {
    return cachedFirebaseCerts.certs;
  }
  const resp = await fetch(
    'https://www.googleapis.com/robot/v1/metadata/x509/securetoken@system.gserviceaccount.com'
  );
  if (!resp.ok) {
    throw new Error('Impossible de récupérer les certificats Firebase.');
  }
  const cacheControl = resp.headers.get('cache-control') || '';
  const maxAgeMatch = cacheControl.match(/max-age=(\d+)/i);
  const ttlMs = (maxAgeMatch ? Number(maxAgeMatch[1]) : 3600) * 1000;
  const certs = (await resp.json()) as Record<string, string>;
  cachedFirebaseCerts = { certs, expiresAt: Date.now() + ttlMs };
  return certs;
}

async function verifyFirebaseAdminJwt(idToken: string): Promise<string | null> {
  const parts = idToken.split('.');
  if (parts.length !== 3) return null;
  try {
    const header = JSON.parse(decodeBase64Url(parts[0]).toString('utf8')) as {
      alg?: string;
      kid?: string;
    };
    const payload = JSON.parse(decodeBase64Url(parts[1]).toString('utf8')) as {
      aud?: string;
      iss?: string;
      exp?: number;
      iat?: number;
      email?: string;
      email_verified?: boolean;
    };
    if (header.alg !== 'RS256' || !header.kid) return null;
    const nowSec = Math.floor(Date.now() / 1000);
    if (
      payload.aud !== FIREBASE_PROJECT_ID ||
      payload.iss !== `https://securetoken.google.com/${FIREBASE_PROJECT_ID}` ||
      typeof payload.exp !== 'number' ||
      payload.exp <= nowSec ||
      typeof payload.email !== 'string' ||
      payload.email.toLowerCase() !== AUTHORIZED_ADMIN_EMAIL ||
      payload.email_verified !== true
    ) {
      return null;
    }

    const certs = await getFirebasePublicCerts();
    const cert = certs[header.kid];
    if (!cert) return null;

    const verifier = crypto.createVerify('RSA-SHA256');
    verifier.update(`${parts[0]}.${parts[1]}`);
    verifier.end();
    const valid = verifier.verify(cert, decodeBase64Url(parts[2]));
    return valid ? payload.email : null;
  } catch {
    return null;
  }
}

async function authenticateAdminRequest(req: express.Request): Promise<string | null> {
  const authHeader = req.headers.authorization || '';
  if (authHeader.startsWith('Bearer ')) {
    const token = authHeader.slice(7).trim();
    const session = adminSessions.get(token);
    if (session && session.expiresAt > Date.now()) {
      return session.actor;
    }
    adminSessions.delete(token);
  }

  const fbHeader = req.headers['x-himara-firebase-token'];
  if (typeof fbHeader === 'string' && fbHeader.trim()) {
    const email = await verifyFirebaseAdminJwt(fbHeader.trim());
    if (email) return email;
  }

  return null;
}

function normalizeReturnOrigin(rawOrigin?: string): string {
  const fallback = (process.env.APP_URL || '').trim() || 'http://localhost:3000';
  const candidate = (rawOrigin ?? '').trim() || fallback;
  try {
    const parsed = new URL(candidate);
    if (parsed.protocol === 'https:' || parsed.protocol === 'http:') {
      return parsed.origin;
    }
  } catch {
    // Fallback below
  }
  try {
    const fallbackUrl = new URL(fallback);
    if (fallbackUrl.protocol === 'https:' || fallbackUrl.protocol === 'http:') {
      return fallbackUrl.origin;
    }
  } catch {
    // Fallback below
  }
  return 'http://localhost:3000';
}

function getGatewayCapabilities() {
  const stripeLive = Boolean((process.env.STRIPE_SECRET_KEY ?? '').trim());
  const paypalLive = Boolean(
    (process.env.PAYPAL_CLIENT_ID ?? '').trim() &&
      (process.env.PAYPAL_CLIENT_SECRET ?? '').trim()
  );
  const cinetpayLive = Boolean(
    (process.env.CINETPAY_API_KEY ?? '').trim() &&
      (process.env.CINETPAY_SITE_ID ?? '').trim()
  );
  const flutterwaveLive = Boolean((process.env.FLUTTERWAVE_SECRET_KEY ?? '').trim());

  return {
    stripeLive,
    paypalLive,
    cinetpayLive,
    flutterwaveLive,
    mobileMoneyGateway: cinetpayLive ? 'CinetPay' : flutterwaveLive ? 'Flutterwave' : null,
  };
}

function getPayPalBaseUrl(): string {
  return process.env.PAYPAL_SANDBOX === 'true'
    ? 'https://api-m.sandbox.paypal.com'
    : 'https://api-m.paypal.com';
}

async function getPayPalAccessToken(): Promise<string> {
  const clientId = (process.env.PAYPAL_CLIENT_ID ?? '').trim();
  const clientSecret = (process.env.PAYPAL_CLIENT_SECRET ?? '').trim();
  const basic = Buffer.from(`${clientId}:${clientSecret}`).toString('base64');
  const resp = await fetch(`${getPayPalBaseUrl()}/v1/oauth2/token`, {
    method: 'POST',
    headers: {
      Authorization: `Basic ${basic}`,
      'Content-Type': 'application/x-www-form-urlencoded',
    },
    body: 'grant_type=client_credentials',
  });
  const data = (await resp.json()) as { access_token?: string; error_description?: string };
  if (!resp.ok || !data.access_token) {
    throw new Error(data.error_description || 'Échec authentification PayPal.');
  }
  return data.access_token;
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '25mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({
      ok: true,
      geminiConfigured: Boolean(
        process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY !== 'MY_GEMINI_API_KEY'
      ),
      appUrl: process.env.APP_URL || null,
      payments: getGatewayCapabilities(),
    });
  });

  app.get('/api/payments/status', (_req, res) => {
    const caps = getGatewayCapabilities();
    res.json({
      serverConnected: true,
      ...caps,
      rails: {
        card: {
          mode: caps.stripeLive ? 'api_direct' : 'manual_transfer_verification',
          provider: caps.stripeLive ? 'Stripe Checkout' : 'Serveur Himara · Vérification référence',
        },
        paypal: {
          mode: caps.paypalLive ? 'api_direct' : 'manual_transfer_verification',
          provider: caps.paypalLive ? 'PayPal Orders v2' : 'Serveur Himara · Vérification référence',
        },
        mpesa: {
          mode: caps.mobileMoneyGateway ? 'api_direct' : 'manual_transfer_verification',
          provider: caps.mobileMoneyGateway || 'Serveur Himara · Vérification SMS ID',
        },
        illicocash: {
          mode: caps.mobileMoneyGateway ? 'api_direct' : 'manual_transfer_verification',
          provider: caps.mobileMoneyGateway || 'Serveur Himara · Vérification SMS ID',
        },
        airtel: {
          mode: caps.mobileMoneyGateway ? 'api_direct' : 'manual_transfer_verification',
          provider: caps.mobileMoneyGateway || 'Serveur Himara · Vérification SMS ID',
        },
        orange: {
          mode: caps.mobileMoneyGateway ? 'api_direct' : 'manual_transfer_verification',
          provider: caps.mobileMoneyGateway || 'Serveur Himara · Vérification SMS ID',
        },
        afrimoney: {
          mode: caps.mobileMoneyGateway ? 'api_direct' : 'manual_transfer_verification',
          provider: caps.mobileMoneyGateway || 'Serveur Himara · Vérification SMS ID',
        },
      },
    });
  });

  app.post('/api/payments/create-session', async (req, res) => {
    try {
      const body = (req.body ?? {}) as {
        buyerName?: unknown;
        buyerEmail?: unknown;
        buyerContact?: unknown;
        paymentMethodId?: unknown;
        paymentMethodName?: unknown;
        beneficiary?: unknown;
        returnOrigin?: unknown;
        items?: unknown;
      };

      const buyerName = typeof body.buyerName === 'string' ? body.buyerName.trim().slice(0, 120) : '';
      const buyerEmail = typeof body.buyerEmail === 'string' ? body.buyerEmail.trim().slice(0, 160) : '';
      const buyerContact =
        typeof body.buyerContact === 'string' ? body.buyerContact.trim().slice(0, 120) : '';
      const paymentMethodId =
        typeof body.paymentMethodId === 'string' ? body.paymentMethodId.trim().slice(0, 40) : 'mpesa';
      const paymentMethodName =
        typeof body.paymentMethodName === 'string' && body.paymentMethodName.trim()
          ? body.paymentMethodName.trim().slice(0, 80)
          : paymentMethodId;
      const beneficiary =
        typeof body.beneficiary === 'string' && body.beneficiary.trim()
          ? body.beneficiary.trim().slice(0, 120)
          : 'Himara Group';

      if (!buyerName) {
        res.status(400).json({ error: 'Le nom complet de l’acheteur est requis.' });
        return;
      }

      if (!Array.isArray(body.items) || body.items.length === 0 || body.items.length > 50) {
        res.status(400).json({ error: 'Le panier envoyé au serveur est vide ou invalide.' });
        return;
      }

      const validatedItems: ServerOrderItem[] = [];
      let totalCents = 0;

      for (const rawItem of body.items) {
        const it = rawItem as Record<string, unknown>;
        const itemId = typeof it?.itemId === 'string' ? it.itemId.trim().slice(0, 120) : '';
        const title = typeof it?.title === 'string' ? it.title.trim().slice(0, 200) : '';
        const branch = typeof it?.branch === 'string' ? it.branch.trim().slice(0, 60) : 'kiosque';
        const downloadLabel =
          typeof it?.downloadLabel === 'string' && it.downloadLabel.trim()
            ? it.downloadLabel.trim().slice(0, 80)
            : 'Télécharger';
        const quantity = Number(it?.quantity);
        const priceUsd = Number(it?.priceUsd);

        if (
          !itemId ||
          !title ||
          !Number.isInteger(quantity) ||
          quantity < 1 ||
          quantity > 99 ||
          !Number.isFinite(priceUsd) ||
          priceUsd < 0 ||
          priceUsd > 100000
        ) {
          res.status(400).json({ error: 'Article ou montant invalide dans la commande.' });
          return;
        }

        const itemCents = Math.round(priceUsd * 100);
        totalCents += itemCents * quantity;
        validatedItems.push({
          itemId,
          title,
          branch,
          quantity,
          priceUsd: Number((itemCents / 100).toFixed(2)),
          downloadLabel,
        });
      }

      const totalUsd = Number((totalCents / 100).toFixed(2));
      const orderId = `CMD-${Date.now().toString().slice(-6)}-${crypto.randomBytes(2).toString('hex').toUpperCase()}`;
      const orderToken = computeOrderToken(orderId);
      const nowIso = new Date().toISOString();
      const returnOrigin = normalizeReturnOrigin(
        typeof body.returnOrigin === 'string' ? body.returnOrigin : undefined
      );
      const caps = getGatewayCapabilities();

      let checkoutUrl: string | undefined;
      let gatewayMode: ServerOrderRecord['gatewayMode'] =
        totalUsd === 0 ? 'instant_free' : 'manual_transfer_verification';
      let gatewayProvider =
        totalUsd === 0
          ? 'Serveur Himara · Accès gratuit'
          : 'Serveur Himara · Validation transfert';
      let gatewaySessionId: string | undefined;
      let status: ServerOrderStatus =
        totalUsd === 0 ? 'Confirmée (Gratuit)' : 'En attente de transfert';

      if (totalUsd > 0) {
        // 1. Real Stripe Checkout for Card
        if (paymentMethodId === 'card' && caps.stripeLive) {
          const stripeKey = (process.env.STRIPE_SECRET_KEY ?? '').trim();
          const params = new URLSearchParams();
          params.set('mode', 'payment');
          params.set(
            'success_url',
            `${returnOrigin}/?payment_return=1&provider=stripe&order_id=${encodeURIComponent(orderId)}&order_token=${encodeURIComponent(orderToken)}&session_id={CHECKOUT_SESSION_ID}`
          );
          params.set(
            'cancel_url',
            `${returnOrigin}/?payment_return=cancelled&order_id=${encodeURIComponent(orderId)}&order_token=${encodeURIComponent(orderToken)}`
          );
          params.set('client_reference_id', orderId);
          if (buyerEmail) params.set('customer_email', buyerEmail);
          validatedItems.forEach((item, idx) => {
            params.set(`line_items[${idx}][price_data][currency]`, 'usd');
            params.set(
              `line_items[${idx}][price_data][product_data][name]`,
              item.title.slice(0, 120)
            );
            params.set(
              `line_items[${idx}][price_data][unit_amount]`,
              String(Math.round(item.priceUsd * 100))
            );
            params.set(`line_items[${idx}][quantity]`, String(item.quantity));
          });

          const stripeResp = await fetch('https://api.stripe.com/v1/checkout/sessions', {
            method: 'POST',
            headers: {
              Authorization: `Bearer ${stripeKey}`,
              'Content-Type': 'application/x-www-form-urlencoded',
            },
            body: params.toString(),
          });
          const stripeData = (await stripeResp.json()) as {
            id?: string;
            url?: string;
            error?: { message?: string };
          };
          if (!stripeResp.ok || !stripeData.url || !stripeData.id) {
            throw new Error(stripeData.error?.message || 'Erreur création session Stripe.');
          }
          checkoutUrl = stripeData.url;
          gatewaySessionId = stripeData.id;
          gatewayMode = 'gateway_redirect';
          gatewayProvider = 'Stripe Checkout';
        }
        // 2. Real PayPal Orders v2
        else if (paymentMethodId === 'paypal' && caps.paypalLive) {
          const accessToken = await getPayPalAccessToken();
          const ppResp = await fetch(`${getPayPalBaseUrl()}/v2/checkout/orders`, {
            method: 'POST',
            headers: {
              Authorization: `Bearer ${accessToken}`,
              'Content-Type': 'application/json',
            },
            body: JSON.stringify({
              intent: 'CAPTURE',
              purchase_units: [
                {
                  reference_id: orderId,
                  description: `Himara Boutique (${validatedItems.length} article(s))`,
                  amount: {
                    currency_code: 'USD',
                    value: totalUsd.toFixed(2),
                  },
                },
              ],
              application_context: {
                brand_name: 'Himara Boutique',
                return_url: `${returnOrigin}/?payment_return=1&provider=paypal&order_id=${encodeURIComponent(orderId)}&order_token=${encodeURIComponent(orderToken)}`,
                cancel_url: `${returnOrigin}/?payment_return=cancelled&order_id=${encodeURIComponent(orderId)}&order_token=${encodeURIComponent(orderToken)}`,
              },
            }),
          });
          const ppData = (await ppResp.json()) as {
            id?: string;
            links?: Array<{ rel?: string; href?: string }>;
            message?: string;
          };
          const approveUrl = ppData.links?.find((l) => l.rel === 'approve')?.href;
          if (!ppResp.ok || !ppData.id || !approveUrl) {
            throw new Error(ppData.message || 'Erreur création commande PayPal.');
          }
          checkoutUrl = approveUrl;
          gatewaySessionId = ppData.id;
          gatewayMode = 'gateway_redirect';
          gatewayProvider = 'PayPal Orders v2';
        }
        // 3. Real CinetPay Mobile Money (DRC & Africa)
        else if (
          ['mpesa', 'illicocash', 'airtel', 'orange', 'afrimoney'].includes(paymentMethodId) &&
          caps.cinetpayLive
        ) {
          const cinetResp = await fetch('https://api-checkout.cinetpay.com/v2/payment', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              apikey: (process.env.CINETPAY_API_KEY ?? '').trim(),
              site_id: (process.env.CINETPAY_SITE_ID ?? '').trim(),
              transaction_id: orderId,
              amount: Math.max(1, Math.round(totalUsd)),
              currency: 'USD',
              description: `Himara Boutique ${orderId}`,
              return_url: `${returnOrigin}/?payment_return=1&provider=cinetpay&order_id=${encodeURIComponent(orderId)}&order_token=${encodeURIComponent(orderToken)}`,
              notify_url: `${returnOrigin}/api/payments/webhook/cinetpay`,
              customer_name: buyerName,
              customer_email: buyerEmail || 'client@himara.boutique',
              customer_phone_number: buyerContact || '+243980101075',
              channels: 'ALL',
            }),
          });
          const cinetData = (await cinetResp.json()) as {
            code?: string;
            message?: string;
            data?: { payment_url?: string; payment_token?: string };
          };
          if (!cinetResp.ok || !cinetData.data?.payment_url) {
            throw new Error(cinetData.message || 'Erreur initialisation passerelle CinetPay.');
          }
          checkoutUrl = cinetData.data.payment_url;
          gatewaySessionId = cinetData.data.payment_token || orderId;
          gatewayMode = 'gateway_redirect';
          gatewayProvider = 'CinetPay';
        }
        // 4. Real Flutterwave Mobile Money / Card
        else if (
          ['mpesa', 'illicocash', 'airtel', 'orange', 'afrimoney'].includes(paymentMethodId) &&
          caps.flutterwaveLive
        ) {
          const flwKey = (process.env.FLUTTERWAVE_SECRET_KEY ?? '').trim();
          const flwResp = await fetch('https://api.flutterwave.com/v3/payments', {
            method: 'POST',
            headers: {
              Authorization: `Bearer ${flwKey}`,
              'Content-Type': 'application/json',
            },
            body: JSON.stringify({
              tx_ref: orderId,
              amount: totalUsd.toFixed(2),
              currency: 'USD',
              redirect_url: `${returnOrigin}/?payment_return=1&provider=flutterwave&order_id=${encodeURIComponent(orderId)}&order_token=${encodeURIComponent(orderToken)}`,
              customer: {
                email: buyerEmail || 'client@himara.boutique',
                name: buyerName,
                phonenumber: buyerContact || '',
              },
              customizations: {
                title: 'Himara Boutique',
                description: `Commande ${orderId}`,
              },
            }),
          });
          const flwData = (await flwResp.json()) as {
            status?: string;
            message?: string;
            data?: { link?: string };
          };
          if (!flwResp.ok || !flwData.data?.link) {
            throw new Error(flwData.message || 'Erreur initialisation Flutterwave.');
          }
          checkoutUrl = flwData.data.link;
          gatewaySessionId = orderId;
          gatewayMode = 'gateway_redirect';
          gatewayProvider = 'Flutterwave';
        }
      }

      const record: ServerOrderRecord = {
        id: orderId,
        date: new Date().toLocaleDateString('fr-FR'),
        buyerName,
        buyerEmail: buyerEmail || undefined,
        buyerContact: buyerContact || undefined,
        paymentMethodId,
        paymentMethod: paymentMethodName,
        beneficiary,
        items: validatedItems,
        totalUsd,
        status,
        gatewayMode,
        gatewayProvider,
        gatewaySessionId,
        updatedAt: nowIso,
      };

      const orders = readOrders();
      orders.unshift(record);
      writeOrders(orders);

      res.status(201).json({
        order: { ...record, orderToken },
        checkoutUrl,
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Erreur création commande serveur.';
      res.status(500).json({ error: message });
    }
  });

  app.post('/api/payments/confirm-transfer', (req, res) => {
    const body = (req.body ?? {}) as {
      orderId?: unknown;
      orderToken?: unknown;
      transactionRef?: unknown;
      buyerContact?: unknown;
    };

    const orderId = typeof body.orderId === 'string' ? body.orderId.trim() : '';
    const orderToken = typeof body.orderToken === 'string' ? body.orderToken.trim() : '';
    const transactionRef =
      typeof body.transactionRef === 'string' ? body.transactionRef.trim().slice(0, 120) : '';
    const buyerContact =
      typeof body.buyerContact === 'string' ? body.buyerContact.trim().slice(0, 120) : '';

    if (!orderId || !verifyOrderToken(orderId, orderToken)) {
      res.status(403).json({ error: 'Jeton de commande invalide ou expiré.' });
      return;
    }
    if (transactionRef.length < 4) {
      res.status(400).json({
        error: 'Veuillez saisir la référence exacte du transfert (au moins 4 caractères).',
      });
      return;
    }

    const orders = readOrders();
    const idx = orders.findIndex((o) => o.id === orderId);
    if (idx === -1) {
      res.status(404).json({ error: 'Commande introuvable sur le serveur.' });
      return;
    }

    orders[idx] = {
      ...orders[idx],
      transactionRef,
      buyerContact: buyerContact || orders[idx].buyerContact,
      status:
        orders[idx].status === 'Payée & Confirmée' || orders[idx].status === 'Confirmée (Gratuit)'
          ? orders[idx].status
          : 'Preuve soumise · En vérification admin',
      updatedAt: new Date().toISOString(),
    };
    writeOrders(orders);

    res.json({ order: { ...orders[idx], orderToken } });
  });

  app.get('/api/payments/verify-session', async (req, res) => {
    try {
      const orderId = typeof req.query.order_id === 'string' ? req.query.order_id.trim() : '';
      const orderToken =
        typeof req.query.order_token === 'string' ? req.query.order_token.trim() : '';
      const provider = typeof req.query.provider === 'string' ? req.query.provider.trim() : '';
      const sessionId =
        typeof req.query.session_id === 'string' ? req.query.session_id.trim() : '';
      const paypalToken = typeof req.query.token === 'string' ? req.query.token.trim() : '';
      const flwTxId =
        typeof req.query.transaction_id === 'string' ? req.query.transaction_id.trim() : '';

      if (!orderId || !verifyOrderToken(orderId, orderToken)) {
        res.status(403).json({ error: 'Vérification refusée : jeton commande invalide.' });
        return;
      }

      const orders = readOrders();
      const idx = orders.findIndex((o) => o.id === orderId);
      if (idx === -1) {
        res.status(404).json({ error: 'Commande introuvable.' });
        return;
      }

      const order = orders[idx];
      let paid =
        order.status === 'Payée & Confirmée' || order.status === 'Confirmée (Gratuit)';
      let transactionRef = order.transactionRef;

      if (!paid && provider === 'stripe' && (sessionId || order.gatewaySessionId)) {
        const stripeKey = (process.env.STRIPE_SECRET_KEY ?? '').trim();
        if (stripeKey) {
          const targetSession = sessionId || order.gatewaySessionId || '';
          const resp = await fetch(
            `https://api.stripe.com/v1/checkout/sessions/${encodeURIComponent(targetSession)}`,
            { headers: { Authorization: `Bearer ${stripeKey}` } }
          );
          const data = (await resp.json()) as {
            payment_status?: string;
            payment_intent?: string;
          };
          if (resp.ok && data.payment_status === 'paid') {
            paid = true;
            transactionRef = data.payment_intent || targetSession;
          }
        }
      } else if (!paid && provider === 'paypal' && (paypalToken || order.gatewaySessionId)) {
        const caps = getGatewayCapabilities();
        if (caps.paypalLive) {
          const accessToken = await getPayPalAccessToken();
          const targetPpOrder = paypalToken || order.gatewaySessionId || '';
          const resp = await fetch(
            `${getPayPalBaseUrl()}/v2/checkout/orders/${encodeURIComponent(targetPpOrder)}/capture`,
            {
              method: 'POST',
              headers: {
                Authorization: `Bearer ${accessToken}`,
                'Content-Type': 'application/json',
              },
            }
          );
          const data = (await resp.json()) as { status?: string; id?: string };
          if (resp.ok && data.status === 'COMPLETED') {
            paid = true;
            transactionRef = data.id || targetPpOrder;
          }
        }
      } else if (!paid && provider === 'cinetpay') {
        const caps = getGatewayCapabilities();
        if (caps.cinetpayLive) {
          const resp = await fetch('https://api-checkout.cinetpay.com/v2/payment/check', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              apikey: (process.env.CINETPAY_API_KEY ?? '').trim(),
              site_id: (process.env.CINETPAY_SITE_ID ?? '').trim(),
              transaction_id: orderId,
            }),
          });
          const data = (await resp.json()) as {
            data?: { status?: string; operator_id?: string };
          };
          if (resp.ok && data.data?.status === 'ACCEPTED') {
            paid = true;
            transactionRef = data.data.operator_id || orderId;
          }
        }
      } else if (!paid && provider === 'flutterwave' && flwTxId) {
        const flwKey = (process.env.FLUTTERWAVE_SECRET_KEY ?? '').trim();
        if (flwKey) {
          const resp = await fetch(
            `https://api.flutterwave.com/v3/transactions/${encodeURIComponent(flwTxId)}/verify`,
            { headers: { Authorization: `Bearer ${flwKey}` } }
          );
          const data = (await resp.json()) as {
            data?: { status?: string; tx_ref?: string; flw_ref?: string };
          };
          if (resp.ok && data.data?.status === 'successful' && data.data?.tx_ref === orderId) {
            paid = true;
            transactionRef = data.data.flw_ref || flwTxId;
          }
        }
      }

      if (paid) {
        orders[idx] = {
          ...order,
          status: order.totalUsd === 0 ? 'Confirmée (Gratuit)' : 'Payée & Confirmée',
          transactionRef,
          updatedAt: new Date().toISOString(),
        };
        writeOrders(orders);
      }

      res.json({ order: { ...orders[idx], orderToken }, verified: paid });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Erreur vérification paiement.';
      res.status(500).json({ error: message });
    }
  });

  app.post('/api/payments/webhook/cinetpay', (_req, res) => {
    res.status(200).json({ received: true });
  });

  app.get('/api/orders/:id', (req, res) => {
    const orderId = req.params.id;
    const token = typeof req.query.order_token === 'string' ? req.query.order_token : '';
    if (!verifyOrderToken(orderId, token)) {
      res.status(403).json({ error: 'Accès refusé à cette commande.' });
      return;
    }
    const order = readOrders().find((o) => o.id === orderId);
    if (!order) {
      res.status(404).json({ error: 'Commande introuvable.' });
      return;
    }
    res.json({ order: { ...order, orderToken: token } });
  });

  app.get('/api/admin/auth/status', (_req, res) => {
    res.json({
      passcodeConfigured: isPasscodeConfigured(),
      envPasscodeSet: Boolean((process.env.HIMARA_ADMIN_PASSCODE ?? '').trim()),
    });
  });

  app.post('/api/admin/auth/claim', (req, res) => {
    if (isPasscodeConfigured()) {
      res.status(409).json({
        error: 'Un code Administrateur est déjà configuré. Utilisez la connexion Administrateur.',
      });
      return;
    }
    const passcode = typeof req.body?.passcode === 'string' ? req.body.passcode.trim() : '';
    if (passcode.length < 8) {
      res.status(400).json({ error: 'Le mot de passe Administrateur doit contenir au moins 8 caractères.' });
      return;
    }
    ensureDataDir();
    const salt = crypto.randomBytes(16).toString('hex');
    const hash = crypto.scryptSync(passcode, salt, 64).toString('hex');
    fs.writeFileSync(ADMIN_AUTH_FILE, JSON.stringify({ salt, hash }, null, 2), { mode: 0o600 });
    const sessionToken = mintAdminSession('Admin Local (Passcode)');
    res.status(201).json({ sessionToken });
  });

  app.post('/api/admin/auth/login', (req, res) => {
    const passcode = typeof req.body?.passcode === 'string' ? req.body.passcode.trim() : '';
    if (!passcode) {
      res.status(400).json({ error: 'Mot de passe requis.' });
      return;
    }
    const envPass = (process.env.HIMARA_ADMIN_PASSCODE ?? '').trim();
    if (envPass) {
      if (!timingSafeStringEqual(passcode, envPass)) {
        res.status(401).json({ error: 'Code Administrateur incorrect.' });
        return;
      }
      res.json({ sessionToken: mintAdminSession('Admin (Env Secret)') });
      return;
    }
    const stored = readStoredAdminAuth();
    if (!stored || !verifyScryptPassword(passcode, stored.salt, stored.hash)) {
      res.status(401).json({ error: 'Code Administrateur incorrect.' });
      return;
    }
    res.json({ sessionToken: mintAdminSession('Admin Local') });
  });

  app.get('/api/orders', async (req, res) => {
    const actor = await authenticateAdminRequest(req);
    if (!actor) {
      res.status(401).json({
        error:
          'Authentification Administrateur requise pour consulter les paiements clients.',
      });
      return;
    }
    res.json({ orders: readOrders(), actor });
  });

  app.post('/api/orders/:id/status', async (req, res) => {
    const actor = await authenticateAdminRequest(req);
    if (!actor) {
      res.status(401).json({ error: 'Authentification Administrateur requise.' });
      return;
    }

    const orderId = req.params.id;
    const body = (req.body ?? {}) as { status?: unknown; adminNote?: unknown };
    const allowed: ServerOrderStatus[] = [
      'Confirmée (Gratuit)',
      'En attente de transfert',
      'Preuve soumise · En vérification admin',
      'Payée & Confirmée',
      'Refusée',
    ];
    if (typeof body.status !== 'string' || !allowed.includes(body.status as ServerOrderStatus)) {
      res.status(400).json({ error: 'Statut de commande invalide.' });
      return;
    }

    const orders = readOrders();
    const idx = orders.findIndex((o) => o.id === orderId);
    if (idx === -1) {
      res.status(404).json({ error: 'Commande introuvable.' });
      return;
    }

    orders[idx] = {
      ...orders[idx],
      status: body.status as ServerOrderStatus,
      adminNote:
        typeof body.adminNote === 'string' ? body.adminNote.trim().slice(0, 240) : orders[idx].adminNote,
      updatedAt: new Date().toISOString(),
    };
    writeOrders(orders);
    res.json({ order: orders[idx], updatedBy: actor });
  });

  app.get('/api/catalog', (_req, res) => {
    res.json(readServerCatalog());
  });

  app.post('/api/catalog/item', (req, res) => {
    const raw = (req.body ?? {}) as Record<string, unknown>;
    const id = typeof raw.id === 'string' ? raw.id.trim().slice(0, 120) : '';
    const title = typeof raw.title === 'string' ? raw.title.trim().slice(0, 200) : '';
    const branch = typeof raw.branch === 'string' ? raw.branch.trim().slice(0, 60) : '';
    if (!id || !title || !branch) {
      res.status(400).json({ error: 'Article invalide (id, titre et branche requis).' });
      return;
    }
    const catalog = readServerCatalog();
    catalog.items = [raw, ...catalog.items.filter((i) => i.id !== id)];
    writeServerCatalog(catalog);
    res.status(201).json({ ok: true, id });
  });

  app.post('/api/catalog/shop', (req, res) => {
    const raw = (req.body ?? {}) as Record<string, unknown>;
    const id = typeof raw.id === 'string' ? raw.id.trim().slice(0, 120) : '';
    const shopName = typeof raw.shopName === 'string' ? raw.shopName.trim().slice(0, 160) : '';
    const slug = typeof raw.slug === 'string' ? raw.slug.trim().slice(0, 120) : '';
    if (!id || !shopName || !slug) {
      res.status(400).json({ error: 'Boutique invalide (id, nom et slug requis).' });
      return;
    }
    const catalog = readServerCatalog();
    catalog.sellerShops = [raw, ...catalog.sellerShops.filter((s) => s.id !== id)];
    writeServerCatalog(catalog);
    res.status(201).json({ ok: true, id });
  });

  app.post('/api/catalog/job', (req, res) => {
    const raw = (req.body ?? {}) as Record<string, unknown>;
    const id = typeof raw.id === 'string' ? raw.id.trim().slice(0, 120) : '';
    const title = typeof raw.title === 'string' ? raw.title.trim().slice(0, 200) : '';
    if (!id || !title) {
      res.status(400).json({ error: 'Offre invalide (id et titre requis).' });
      return;
    }
    const catalog = readServerCatalog();
    catalog.jobOffers = [raw, ...catalog.jobOffers.filter((j) => j.id !== id)];
    writeServerCatalog(catalog);
    res.status(201).json({ ok: true, id });
  });

  app.get('/api/kwiti/prompts', (_req, res) => {
    res.json({
      routes: MR_KWITI_ROUTES,
      tarifsDelaisSource: MR_KWITI_TARIFS_DELAIS_SOURCE,
    });
  });

  app.post('/api/kwiti/route', async (req, res) => {
    try {
      const body = (req.body ?? {}) as KwitiRequestBody;
      const mode =
        body.mode === 'messagerie' || body.mode === 'support' || body.mode === 'innovation'
          ? body.mode
          : 'auto';
      const data = await runKwitiRoute(mode, body);
      res.json(data);
    } catch (err) {
      const formatted = formatApiError(err);
      res.status(formatted.status).json({ error: formatted.message, code: formatted.code });
    }
  });

  app.post('/api/kwiti/messagerie', async (req, res) => {
    try {
      const data = await runKwitiRoute('messagerie', (req.body ?? {}) as KwitiRequestBody);
      res.json(data);
    } catch (err) {
      const formatted = formatApiError(err);
      res.status(formatted.status).json({ error: formatted.message, code: formatted.code });
    }
  });

  app.post('/api/kwiti/support', async (req, res) => {
    try {
      const data = await runKwitiRoute('support', (req.body ?? {}) as KwitiRequestBody);
      res.json(data);
    } catch (err) {
      const formatted = formatApiError(err);
      res.status(formatted.status).json({ error: formatted.message, code: formatted.code });
    }
  });

  app.post('/api/kwiti/innovation', async (req, res) => {
    try {
      const data = await runKwitiRoute('innovation', (req.body ?? {}) as KwitiRequestBody);
      res.json(data);
    } catch (err) {
      const formatted = formatApiError(err);
      res.status(formatted.status).json({ error: formatted.message, code: formatted.code });
    }
  });

  app.get('/api/ai/knowledge', (_req, res) => {
    res.json({
      model: KWITI_MODEL,
      knowledgeChars: HIMARA_MASTER_KNOWLEDGE.length,
      builtInAgents: Object.values(HIMARA_BUILT_IN_AGENTS).map((a) => ({
        id: a.id,
        name: a.name,
        title: a.title,
        roleDescription: a.roleDescription,
      })),
      kwitiRoutes: MR_KWITI_ROUTES.map((r) => ({
        id: r.id,
        title: r.title,
        endpoint: r.endpoint,
      })),
    });
  });

  app.post('/api/ai/agent', async (req, res) => {
    try {
      const body = (req.body ?? {}) as UnifiedAgentRequestBody;
      const agentId = (body.agentId ?? 'king').trim() || 'king';
      const attachments = Array.isArray(body.attachments) ? body.attachments : [];
      const rawMessage = (body.message ?? '').trim();
      const message =
        rawMessage ||
        (attachments.length > 0
          ? 'Analyse les fichiers importés et donne un retour complet et concret.'
          : '');

      if (!message) {
        res.status(400).json({ error: 'Le message ne peut pas être vide.', code: 'EMPTY_MESSAGE' });
        return;
      }

      const ai = getGeminiClient();
      const normalizedId = agentId.toLowerCase();
      const builtIn =
        normalizedId === 'king' || normalizedId === 'wonder' || normalizedId === 'boss'
          ? HIMARA_BUILT_IN_AGENTS[normalizedId]
          : null;
      const agentName = body.agentName?.trim() || builtIn?.name || 'Assistant Himara';

      const systemInstruction = `${buildAgentSystemInstruction({
        agentId,
        agentName,
        agentRole: body.agentRole,
        adminDirective: body.adminDirective,
        storeContextSummary: body.storeContextSummary,
      })}\n\n${MR_KWITI_TARIFS_DELAIS_SOURCE}`;

      const history = Array.isArray(body.history) ? body.history.slice(-12) : [];
      const contents: Content[] = history
        .filter((turn) => typeof turn?.text === 'string' && turn.text.trim().length > 0)
        .map((turn) => ({
          role: turn.sender === 'user' ? 'user' : 'model',
          parts: [{ text: turn.text }],
        }));

      const langHint =
        body.langue && body.langue !== 'Auto' ? `[Langue souhaitée : ${body.langue}]\n` : '';
      const userParts: Part[] = [
        { text: `${langHint}${message}` },
        ...(attachments.length > 0 ? await buildAttachmentParts(attachments) : []),
      ];

      contents.push({
        role: 'user',
        parts: userParts,
      });

      const { response, usedModel } = await generateContentWithModelFailover(ai, {
        contents,
        config: {
          systemInstruction,
          thinkingConfig: { thinkingLevel: ThinkingLevel.MEDIUM },
        },
      });

      const reply = (response.text ?? '').trim();
      if (!reply) {
        throw new Error(`Réponse vide reçue de ${agentName}.`);
      }

      res.json({
        agentId,
        agentName,
        reply,
        model: usedModel,
      });
    } catch (err) {
      const formatted = formatApiError(err);
      res.status(formatted.status).json({ error: formatted.message, code: formatted.code });
    }
  });

  app.post('/api/ai/create-shop', async (req, res) => {
    try {
      const body = (req.body ?? {}) as CreateShopAiRequestBody;
      const idea = (body.prompt ?? '').trim();
      if (!idea) {
        res.status(400).json({
          error: 'Décrivez la boutique en ligne que vous souhaitez créer.',
          code: 'EMPTY_SHOP_PROMPT',
        });
        return;
      }

      const ai = getGeminiClient();
      const agentId = (body.agentId ?? 'wonder').trim().toLowerCase() || 'wonder';
      const systemInstruction = `${buildAgentSystemInstruction({
        agentId,
        storeContextSummary: body.storeContextSummary,
      })}\n\n${MR_KWITI_TARIFS_DELAIS_SOURCE}`;

      const builderPrompt = [
        'MISSION PRIORITAIRE : CONCEPTION COMPLÈTE D’UNE BOUTIQUE EN LIGNE SUR HIMARA BOUTIQUE.',
        `Idée du créateur : "${idea}"`,
        body.ownerName ? `Nom vendeur / fondateur fourni : ${body.ownerName}` : '',
        body.country ? `Pays cible : ${body.country}` : '',
        body.language ? `Langue souhaitée : ${body.language}` : '',
        '',
        'Génère une boutique en ligne complète, crédible, commerciale et prête à ouvrir immédiatement sur Himara Boutique :',
        '1) Nom de boutique distinctif, slug URL propre (minuscules et tirets), slogan vendeur, spécialité claire, pays et langue.',
        '2) Une stratégie de lancement concrète adaptée au contexte mobile/Mobile Money et international.',
        '3) Exactement 3 articles de démarrage prêts à être publiés dans la boutique (mélanges possibles entre Himara App `branch="app"` et Himara Kiosque `branch="kiosque"` selon l’activité, avec titres accrocheurs, résumés courts ≤ 280 caractères, descriptions détaillées et prix réalistes en USD).',
      ]
        .filter(Boolean)
        .join('\n');

      const { response, usedModel } = await generateContentWithModelFailover(ai, {
        contents: builderPrompt,
        config: {
          systemInstruction,
          thinkingConfig: { thinkingLevel: ThinkingLevel.MEDIUM },
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              shopName: { type: Type.STRING },
              slug: { type: Type.STRING },
              ownerName: { type: Type.STRING },
              tagline: { type: Type.STRING },
              specialty: { type: Type.STRING },
              country: { type: Type.STRING },
              language: { type: Type.STRING },
              welcomeHeadline: { type: Type.STRING },
              launchStrategy: { type: Type.STRING },
              recommendedCommission: { type: Type.NUMBER },
              starterItems: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    title: { type: Type.STRING },
                    subtitle: { type: Type.STRING },
                    category: { type: Type.STRING },
                    branch: {
                      type: Type.STRING,
                      description: 'Must be "app" or "kiosque"',
                    },
                    priceUsd: { type: Type.NUMBER },
                    summary: { type: Type.STRING },
                    description: { type: Type.STRING },
                    formatOrType: { type: Type.STRING },
                    downloadLabel: { type: Type.STRING },
                  },
                  required: [
                    'title',
                    'category',
                    'branch',
                    'priceUsd',
                    'summary',
                    'description',
                    'downloadLabel',
                  ],
                },
              },
            },
            required: [
              'shopName',
              'slug',
              'ownerName',
              'tagline',
              'specialty',
              'country',
              'language',
              'welcomeHeadline',
              'launchStrategy',
              'recommendedCommission',
              'starterItems',
            ],
          },
        },
      });

      const rawText = (response.text ?? '').trim();
      const parsed = JSON.parse(rawText) as {
        shopName?: string;
        slug?: string;
        ownerName?: string;
        tagline?: string;
        specialty?: string;
        country?: string;
        language?: string;
        welcomeHeadline?: string;
        launchStrategy?: string;
        recommendedCommission?: number;
        starterItems?: Array<{
          title?: string;
          subtitle?: string;
          category?: string;
          branch?: string;
          priceUsd?: number;
          summary?: string;
          description?: string;
          formatOrType?: string;
          downloadLabel?: string;
        }>;
      };

      const safeShopName = (parsed.shopName || 'Ma Boutique Himara').trim();
      const cleanSlug = (parsed.slug || safeShopName)
        .toLowerCase()
        .normalize('NFD')
        .replace(/[\u0300-\u036f]/g, '')
        .replace(/[^a-z0-9]+/g, '-')
        .replace(/^-+|-+$/g, '') || `boutique-${Date.now()}`;

      const normalizedItems = (Array.isArray(parsed.starterItems) ? parsed.starterItems : [])
        .slice(0, 4)
        .map((it) => {
          const branch = it.branch === 'app' ? 'app' : 'kiosque';
          const price = Number.isFinite(it.priceUsd) ? Math.max(0, Number(it.priceUsd)) : 5;
          return {
            title: (it.title || 'Article de lancement').trim(),
            subtitle: (it.subtitle || safeShopName).trim(),
            category: (it.category || (branch === 'app' ? 'Productivité' : 'Livres')).trim(),
            branch,
            priceUsd: Number(price.toFixed(2)),
            summary: (it.summary || parsed.tagline || 'Article officiel de la boutique.').slice(0, 300),
            description: (it.description || it.summary || parsed.tagline || '').trim(),
            formatOrType: (
              it.formatOrType || (branch === 'app' ? 'Android APK / Web' : 'Livre numérique PDF')
            ).trim(),
            downloadLabel: (it.downloadLabel || (price === 0 ? 'Télécharger' : 'Acheter & Ouvrir')).trim(),
          };
        });

      res.json({
        agentId,
        model: usedModel,
        shopBlueprint: {
          shopName: safeShopName,
          slug: cleanSlug,
          ownerName: (body.ownerName || parsed.ownerName || 'Fondateur Himara').trim(),
          tagline: (parsed.tagline || 'Boutique en ligne propulsée par Himara Boutique.').trim(),
          specialty: (parsed.specialty || 'Créations numériques & commerce en ligne').trim(),
          country: (body.country || parsed.country || 'RD Congo').trim(),
          language: (body.language || parsed.language || 'Français').trim(),
          welcomeHeadline: (parsed.welcomeHeadline || safeShopName).trim(),
          launchStrategy: (parsed.launchStrategy || '').trim(),
          recommendedCommission: parsed.recommendedCommission === 25 ? 25 : 15,
          starterItems: normalizedItems,
        },
      });
    } catch (err) {
      const formatted = formatApiError(err);
      res.status(formatted.status).json({ error: formatted.message, code: formatted.code });
    }
  });

  const isProd = process.env.NODE_ENV === 'production';
  const distDir = path.resolve(__dirname, 'dist');

  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else if (fs.existsSync(distDir)) {
    app.use(express.static(distDir));
    app.use((req, res, next) => {
      if (req.path.startsWith('/api/')) {
        next();
        return;
      }
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const port = Number(process.env.PORT) || 3000;
  app.listen(port, '0.0.0.0', () => {
    console.log(`Himara Boutique server listening on http://0.0.0.0:${port}`);
  });
}

void startServer();
