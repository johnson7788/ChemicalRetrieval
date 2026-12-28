"""Run from the repository root: python -m backend.server"""

import base64
import json
import mimetypes
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from rdkit import Chem

from . import molecules, specialists

DIST = Path(__file__).resolve().parents[1] / 'frontend/dist'
LIMIT = 8 * 1024 * 1024
HEAVY = threading.BoundedSemaphore(1)


def text(value, n=1024):
    if not isinstance(value, str) or len(value) > n:
        raise ValueError('输入格式或长度不正确')
    return value.strip()


def api(path, payload):
    started = time.perf_counter()
    if path == '/api/models':
        return {'rdkit': True, 'morgan': True, 'gine': molecules.available(), **specialists.available()}
    if path == '/api/example':
        return specialists.example()
    if path == '/api/draw':
        block = payload.get('molblock')
        if not isinstance(block, str) or len(block) > 100000:
            raise ValueError('无效的结构文件')
        mol = Chem.MolFromMolBlock(block)
        if mol is None or not mol.GetNumAtoms():
            raise ValueError('无法解析，请核对元素和键级')
        return {'smiles': Chem.MolToSmiles(mol)}
    limit = payload.get('limit', 20)
    if type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError('返回数量应为 1–50')
    model = text(payload.get('model', 'rdkit'))
    if path in ('/api/preview', '/api/search'):
        mode = payload.get('mode', 'exact')
        if mode not in ('exact', 'similarity', 'substructure'):
            raise ValueError('未知检索方式')
        query = text(payload.get('query'))
        if not query:
            raise ValueError('请填写结构')
        if path == '/api/preview':
            return molecules.preview(query, mode)
        if model not in (('morgan', 'gine') if mode == 'similarity' else ('rdkit',)):
            raise ValueError('模型与检索方式不匹配')
        with HEAVY:
            items = molecules.search(query, mode, model, limit, mode == 'similarity' and payload.get('exclude') is True)
    elif path == '/api/reaction':
        rows = payload.get('reactants')
        if not isinstance(rows, list) or not 1 <= len(rows) <= 12 or model not in ('c1','fingerprint'):
            raise ValueError('请检查反应物和检索模型')
        with HEAVY:
            items = specialists.reaction([text(x) for x in rows], text(payload.get('conditions','')), model, limit)
    elif path == '/api/image':
        data = base64.b64decode(text(payload.get('image'), LIMIT*2), validate=True)
        if not data or len(data) > LIMIT:
            raise ValueError('请选择 8 MB 以内的图片')
        with HEAVY:
            if model == 'decimer':
                return {'smiles': specialists.recognize(data), 'model': model}
            if model != 'b3':
                raise ValueError('不支持的图像模型')
            items = specialists.image_search(data, limit)
    else:
        raise ValueError('未知接口')
    return {'items':items, 'model':model, 'seconds':round(time.perf_counter()-started, 3),
            'library':'ORD · V4' if path == '/api/reaction' else 'PubChem · 100k'}


class Handler(BaseHTTPRequestHandler):
    def respond(self, data, status=200, mime='application/json; charset=utf-8'):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(data)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == '/api/health':
            return self.respond({'status':'ok'})
        if path in ('/api/models','/api/example'):
            return self.dispatch(path, {})
        file = (DIST / (path.lstrip('/') or 'index.html')).resolve()
        if not file.is_relative_to(DIST) or not file.is_file():
            return self.respond({'error':'页面不存在，请确认已构建前端'}, 404)
        self.respond(file.read_bytes(), mime=mimetypes.guess_type(file)[0] or 'application/octet-stream')

    do_HEAD = do_GET

    def do_POST(self):
        if self.headers.get_content_type() != 'application/json':
            return self.respond({'error':'需要 JSON 请求'}, 415)
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= LIMIT*1.5:
                return self.respond({'error':'请求大小超出限制'}, 413)
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload, dict):
                raise ValueError
        except ValueError:
            return self.respond({'error':'无效的 JSON 请求'}, 400)
        self.dispatch(urlsplit(self.path).path, payload)

    def dispatch(self, path, payload):
        try:
            self.respond(api(path, payload))
        except ValueError as exc:
            self.respond({'error':str(exc)}, 400)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            traceback.print_exc()
            self.respond({'error':'处理失败，请检查本地模型、数据与服务日志'}, 500)


if __name__ == '__main__':
    port = int(os.getenv('PORT', '8765'))
    with ThreadingHTTPServer(('127.0.0.1', port), Handler) as server:
        print(f'ChemRetrieval http://127.0.0.1:{port}', flush=True)
        server.serve_forever()
