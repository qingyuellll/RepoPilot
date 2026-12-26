import { NextRequest } from "next/server";

// 浏览器只访问同源 /api/proxy。后端地址与 token 保存在服务端环境变量，
// 不再通过 NEXT_PUBLIC_* 内联进浏览器 bundle。
export const dynamic = "force-dynamic";
export const runtime = "nodejs";

const BACKEND = (process.env.REPOPILOT_API ?? "http://127.0.0.1:8000").replace(/\/$/, "");
const TOKEN = process.env.REPOPILOT_API_TOKEN ?? "";

type Ctx = { params: Promise<{ path: string[] }> };

async function proxy(req: NextRequest, ctx: Ctx): Promise<Response> {
  const { path } = await ctx.params;
  const search = new URL(req.url).search;
  const target = `${BACKEND}/${path.map(encodeURIComponent).join("/")}${search}`;

  const headers = new Headers(req.headers);
  headers.delete("host");
  headers.delete("connection");
  if (TOKEN) headers.set("X-RepoPilot-Token", TOKEN);

  // 文件夹上传可能有几百 MB，保持流式转发，避免代理把整个表单读进 Node 内存。
  const body = req.method === "GET" || req.method === "HEAD" ? undefined : req.body;

  const upstream = await fetch(target, {
    method: req.method,
    headers,
    body,
    cache: "no-store",
    redirect: "manual",
    duplex: "half",
  } as RequestInit & { duplex: "half" });

  const out = new Headers(upstream.headers);
  // fetch 已解压响应体；保留原 content-encoding/content-length 会让浏览器再次解码失败。
  out.delete("content-encoding");
  out.delete("content-length");
  return new Response(upstream.body, { status: upstream.status, headers: out });
}

export { proxy as GET, proxy as POST };
