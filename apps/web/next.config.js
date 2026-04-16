const path = require("path");

/** @type {import('next').NextConfig} */
const nextConfig = {
  transpilePackages: ["@math-tutor/core"],
  outputFileTracingRoot: path.join(__dirname, "../../"),
};

module.exports = nextConfig;

