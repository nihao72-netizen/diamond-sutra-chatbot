import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// GitHub Pages 주소가 https://<계정>.github.io/diamond-sutra-chatbot/ 이므로 base를 저장소 이름으로 둡니다.
// 커스텀 도메인 루트에 배포하면 '/'로 바꿉니다.
export default defineConfig({
  base: '/diamond-sutra-chatbot/',
  plugins: [react()],
  optimizeDeps: {
    // onnxruntime-web은 wasm 파일을 직접 불러오므로 사전 번들링에서 뺍니다.
    exclude: ['onnxruntime-web'],
  },
})
