const { createClient } = require('redis');

const QUEUE_KEY = process.env.GPU_QUEUE_KEY || 'anyon:gpu:jobs';

let client = null;
async function getClient() {
  if (client) return client;
  client = createClient({ url: process.env.REDIS_URL || 'redis://localhost:6379/0' });
  client.on('error', (e) => console.error('[redis]', e.message));
  await client.connect();
  return client;
}

async function enqueueJob(job) {
  const c = await getClient();
  await c.lPush(QUEUE_KEY, JSON.stringify(job));
}

async function getStatus(jobId) {
  const c = await getClient();
  return c.get(`anyon:gpu:status:${jobId}`);
}

async function getResult(jobId) {
  const c = await getClient();
  const raw = await c.get(`anyon:gpu:result:${jobId}`);
  return raw ? JSON.parse(raw) : null;
}

module.exports = { enqueueJob, getStatus, getResult };
