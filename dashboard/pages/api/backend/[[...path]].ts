import type { NextApiRequest, NextApiResponse } from 'next';
import { proxyBackendRequest } from '../../../lib/backendProxy';

export const config = {
  api: {
    bodyParser: false,
    responseLimit: false,
  },
};

export default async function handler(
  req: NextApiRequest,
  res: NextApiResponse,
): Promise<void> {
  await proxyBackendRequest(req, res);
}
