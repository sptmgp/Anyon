// In-memory stand-in for PrismaClient, same call shapes as our schema.
// Used ONLY to smoke-test route logic in this sandbox (no network to
// binaries.prisma.sh here). On a real machine, `npx prisma generate` +
// `migrate dev` work normally and this file is not needed.
const crypto = require('crypto');

function makeFakePrisma() {
  const users = new Map();
  const circuits = new Map();

  return {
    user: {
      findUnique: async ({ where: { email } }) => {
        for (const u of users.values()) if (u.email === email) return u;
        return null;
      },
      create: async ({ data }) => {
        const user = { id: crypto.randomUUID(), createdAt: new Date(), ...data };
        users.set(user.id, user);
        return user;
      },
    },
    circuit: {
      findMany: async ({ where }) => {
        return [...circuits.values()]
          .filter(c => c.ownerId === where.ownerId)
          .sort((a, b) => b.updatedAt - a.updatedAt);
      },
      create: async ({ data }) => {
        const now = new Date();
        const c = { id: crypto.randomUUID(), createdAt: now, updatedAt: now, ...data };
        circuits.set(c.id, c);
        return c;
      },
      findFirst: async ({ where }) => {
        const c = circuits.get(where.id);
        if (!c || c.ownerId !== where.ownerId) return null;
        return c;
      },
      update: async ({ where: { id }, data }) => {
        const c = circuits.get(id);
        const updated = { ...c, ...data, updatedAt: new Date() };
        circuits.set(id, updated);
        return updated;
      },
      delete: async ({ where: { id } }) => {
        circuits.delete(id);
      },
    },
  };
}
module.exports = { makeFakePrisma };
