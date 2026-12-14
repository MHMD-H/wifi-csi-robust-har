export default {
  async rewrites() {
    return [{ source: "/demo-api/:path*", destination: "http://127.0.0.1:8765/demo-api/:path*" }];
  },
};
