import socket, subprocess, tempfile, json, time, threading, http.client
from pathlib import Path
import sys
binary=str(Path(sys.argv[1]).resolve())
listener=socket.socket();listener.bind(('127.0.0.1',0));listener.listen()
api=socket.socket();api.bind(('127.0.0.1',0));port=api.getsockname()[1];api.close()
received=threading.Event();stop=threading.Event()
def peer():
 c,_=listener.accept();c.settimeout(5)
 try:
  request=json.loads(c.recv(65536).split(b'\n')[0]);received.set()
  job={'blob':'00'*80,'job_id':'zero-target','target':'00000000','algo':'rx/0','seed_hash':'00'*32}
  c.sendall((json.dumps({'id':request['id'],'jsonrpc':'2.0','result':{'id':'test','job':job,'status':'OK'}})+'\n').encode())
  stop.wait(10)
 finally:c.close()
threading.Thread(target=peer,daemon=True).start()
with tempfile.TemporaryDirectory(prefix='xmrig-isolated-') as td:
 config={'autosave':False,'background':False,'colors':False,'donate-level':0,'cpu':False,
 'opencl':False,'cuda':False,'http':{'enabled':True,'host':'127.0.0.1','port':port,'access-token':'isolated-test-token','restricted':False},
 'pools':[{'url':'127.0.0.1:'+str(listener.getsockname()[1]),'user':'test','pass':'test','algo':'rx/0','keepalive':False,'tls':False}]}
 cfg=Path(td)/'config.json';cfg.write_text(json.dumps(config))
 with open(Path(td)/'runtime.log','w') as log:
  proc=subprocess.Popen([binary,'-c',str(cfg),'--no-color','--no-cpu'],stdout=log,stderr=log)
  def request(headers):
   conn=http.client.HTTPConnection('127.0.0.1',port,timeout=2)
   try:
    conn.request('GET','/2/summary',headers=headers);res=conn.getresponse();body=res.read();return res.status,dict(res.getheaders()),body
   finally:conn.close()
  try:
   for _ in range(60):
    try:status,headers,body=request({});break
    except OSError:time.sleep(.1)
   else:raise AssertionError('API did not start')
   assert status==401,status
   assert request({'Authorization':'Bearer wrong'})[0]==403
   status,headers,body=request({'Authorization':'Bearer isolated-test-token','Origin':'https://foreign.invalid'})
   assert status==200,(status,body)
   assert not any(k.lower()=='access-control-allow-origin' for k in headers)
   assert any(k.lower()=='cache-control' and 'no-store' in v for k,v in headers.items())
   def rejected(payload):
    with socket.create_connection(('127.0.0.1',port),timeout=2) as c:
     c.sendall(payload)
     try:r=c.recv(4096)
     except (ConnectionResetError,TimeoutError):r=b''
     assert not r.startswith(b'HTTP/1.1 200'),r[:80]
   rejected(b'GET / HTTP/1.1\r\nHost: localhost\r\nX-Large: '+b'a'*20000+b'\r\n\r\n')
   rejected(b'POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 300000\r\n\r\n'+b'a'*300000)
   assert received.wait(2),'No local stratum login'
   assert proc.poll() is None,'Miner exited on invalid zero target'
   assert request({'Authorization':'Bearer isolated-test-token'})[0]==200
   print(json.dumps({'api_auth':True,'no_wildcard_cors':True,'oversized_requests_rejected':True,'zero_target_did_not_crash':True,'api_still_responsive':True}))
  finally:
   stop.set();proc.terminate()
   try:proc.wait(timeout=5)
   except subprocess.TimeoutExpired:proc.kill();proc.wait()
listener.close()
