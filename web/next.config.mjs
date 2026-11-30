// Static site. Vercel: build as is. GitHub Pages: NEXT_PUBLIC_BASE_PATH=/listen-propose-verify npm run build,
// then publish out/ (copied to ../docs).
const basePath = process.env.NEXT_PUBLIC_BASE_PATH || "";
/** @type {import('next').NextConfig} */
export default { output: "export", basePath, images: { unoptimized: true }, trailingSlash: true };
