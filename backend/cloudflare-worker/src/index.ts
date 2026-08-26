export interface Env {
  AI_CONTAINER_URL: string;
  ALLOWED_ORIGINS?: string;
}

export default {
  async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    const origin = request.headers.get('Origin') || '';
    const allowedOrigins = (env.ALLOWED_ORIGINS || '').split(',').map(s => s.trim());
    
    const isAllowedOrigin = allowedOrigins.includes(origin) || allowedOrigins.includes('*') || origin.includes('localhost') || origin.includes('127.0.0.1');
    const corsOrigin = isAllowedOrigin ? origin || '*' : '*';

    const corsHeaders: Record<string, string> = {
      'Access-Control-Allow-Origin': corsOrigin,
      'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
      'Access-Control-Allow-Headers': 'Content-Type, Authorization, X-Requested-With',
      'Access-Control-Max-Age': '86400',
    };

    if (request.method === 'OPTIONS') {
      return new Response(null, { headers: corsHeaders });
    }

    const url = new URL(request.url);
    const targetBase = (env.AI_CONTAINER_URL || 'http://localhost:8000').replace(/\/$/, '');
    const backendUrl = `${targetBase}${url.pathname}${url.search}`;

    try {
      const init: RequestInit = {
        method: request.method,
        headers: new Headers(request.headers),
        body: ['GET', 'HEAD'].includes(request.method) ? null : request.body,
        redirect: 'follow'
      };

      const resp = await fetch(backendUrl, init);
      const responseHeaders = new Headers(resp.headers);
      
      Object.entries(corsHeaders).forEach(([k, v]) => {
        responseHeaders.set(k, v);
      });

      return new Response(resp.body, {
        status: resp.status,
        statusText: resp.statusText,
        headers: responseHeaders
      });
    } catch (err: any) {
      return new Response(JSON.stringify({
        success: false,
        error: "AI Gateway Container Connection Failed",
        detail: err?.message || String(err)
      }), {
        status: 502,
        headers: {
          ...corsHeaders,
          'Content-Type': 'application/json'
        }
      });
    }
  }
};
