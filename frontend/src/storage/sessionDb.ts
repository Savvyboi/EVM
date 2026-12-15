/**
 * IndexedDB Session History persistence for longitudinal Pulse/Breathing/Tremor/Vibration tracking.
 * Falls back cleanly to in-memory storage when running inside headless/Node test environments.
 */

export interface MeasurementSession {
  id: string;
  createdAt: number;
  preset: 'pulse' | 'breathing' | 'tremor' | 'vibration';
  dominantHz: number;
  bpm?: number;
  breathingRpm?: number;
  hrvRmssdMs?: number;
  peakToPeak?: { value: number; unit: string };
  snrDb: number;
  anomalyFlag: boolean;
  tags: string[];
  note: string;
  thumbnailDataUrl?: string;
}

const DB_NAME = 'evm-session-history';
const STORE_NAME = 'sessions';
const DB_VERSION = 1;

const memoryFallback = new Map<string, MeasurementSession>();

function hasIndexedDb(): boolean {
  return typeof indexedDB !== 'undefined';
}

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        const store = db.createObjectStore(STORE_NAME, { keyPath: 'id' });
        store.createIndex('createdAt', 'createdAt', { unique: false });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('Failed to open IndexedDB'));
  });
}

export async function saveSession(session: MeasurementSession): Promise<MeasurementSession> {
  if (!hasIndexedDb()) {
    memoryFallback.set(session.id, { ...session });
    return session;
  }
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    const store = tx.objectStore(STORE_NAME);
    store.put(session);
    tx.oncomplete = () => {
      db.close();
      resolve(session);
    };
    tx.onerror = () => {
      db.close();
      reject(tx.error ?? new Error('Failed to save session'));
    };
  });
}

export async function listSessions(): Promise<MeasurementSession[]> {
  if (!hasIndexedDb()) {
    return Array.from(memoryFallback.values()).sort((a, b) => b.createdAt - a.createdAt);
  }
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readonly');
    const store = tx.objectStore(STORE_NAME);
    const req = store.getAll();
    req.onsuccess = () => {
      db.close();
      const rows = (req.result as MeasurementSession[]) ?? [];
      rows.sort((a, b) => b.createdAt - a.createdAt);
      resolve(rows);
    };
    req.onerror = () => {
      db.close();
      reject(req.error ?? new Error('Failed to list sessions'));
    };
  });
}

export async function deleteSession(id: string): Promise<void> {
  if (!hasIndexedDb()) {
    memoryFallback.delete(id);
    return;
  }
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    tx.objectStore(STORE_NAME).delete(id);
    tx.oncomplete = () => {
      db.close();
      resolve();
    };
    tx.onerror = () => {
      db.close();
      reject(tx.error ?? new Error('Failed to delete session'));
    };
  });
}

export async function clearSessions(): Promise<void> {
  if (!hasIndexedDb()) {
    memoryFallback.clear();
    return;
  }
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    tx.objectStore(STORE_NAME).clear();
    tx.oncomplete = () => {
      db.close();
      resolve();
    };
    tx.onerror = () => {
      db.close();
      reject(tx.error ?? new Error('Failed to clear sessions'));
    };
  });
}
