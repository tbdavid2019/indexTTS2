// 專為 Gradio 音訊優化的 Cloudflare Worker (v2)
export default {
  async fetch(request, env, ctx) {
    try {
      const config = {
        hostname: '147.5gao.ai',
        port: '7860',
        protocol: 'http:'
      };
      
      const url = new URL(request.url);
      
      // 檢查是否為 Gradio 的檔案請求
      // Gradio 使用 /file=... 或 /file/... 的路徑來提供檔案
      const isGradioFileRequest = url.pathname.startsWith('/file=') || url.pathname.startsWith('/file/');
      
      if (isGradioFileRequest) {
        console.log(`Gradio file request detected: ${url.pathname}`);
      }
      
      // 修改 URL 指向後端服務
      url.hostname = config.hostname;
      url.port = config.port;
      url.protocol = config.protocol;
      
      // 創建新的請求
      const newRequest = new Request(url.toString(), request);
      
      // 刪除 Cloudflare 特有的標頭，避免後端混淆
      newRequest.headers.delete('cf-connecting-ip');
      newRequest.headers.delete('cf-ipcountry');
      newRequest.headers.delete('cf-ray');
      newRequest.headers.delete('cf-visitor');
      
      // 設置正確的 Host 標頭
      newRequest.headers.set('host', `${config.hostname}:${config.port}`);
      
      // 發送請求到後端
      const response = await fetch(newRequest);
      
      // 複製響應，並添加 CORS 標頭，允許跨域訪問
      const newResponse = new Response(response.body, response);
      newResponse.headers.set('Access-Control-Allow-Origin', '*');
      newResponse.headers.set('Access-Control-Allow-Methods', 'GET, POST, PUT, DELETE, OPTIONS');
      newResponse.headers.set('Access-Control-Allow-Headers', 'Content-Type, Authorization');
      
      // 對於檔案請求，可以添加快取控制
      if (isGradioFileRequest && response.ok) {
        newResponse.headers.set('Cache-Control', 'public, max-age=3600');
      }
      
      return newResponse;
      
    } catch (error) {
      console.error('Worker error:', error);
      return new Response(JSON.stringify({
        error: 'Worker Error',
        message: error.message,
        stack: error.stack,
        timestamp: new Date().toISOString()
      }), {
        status: 500,
        headers: {
          'Content-Type': 'application/json',
          'Access-Control-Allow-Origin': '*'
        }
      });
    }
  }
};
