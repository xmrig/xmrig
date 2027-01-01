from pathlib import Path
import socket,ssl,subprocess,tempfile,json,threading,time,hashlib,os
import sys
binary=str(Path(sys.argv[1]).resolve())
with tempfile.TemporaryDirectory(prefix='xmrig-tls-') as td:
 p=Path(td);cert=p/'cert.pem';key=p/'key.pem'
 subprocess.run(['openssl','req','-x509','-newkey','rsa:2048','-nodes','-days','1','-subj','/CN=localhost','-addext','subjectAltName=DNS:localhost,IP:127.0.0.1','-keyout',str(key),'-out',str(cert)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 digest=hashlib.sha256(ssl.PEM_cert_to_DER_cert(cert.read_text())).hexdigest()
 othercert=p/'other.pem';otherkey=p/'other-key.pem'
 subprocess.run(['openssl','req','-x509','-newkey','rsa:2048','-nodes','-days','1','-subj','/CN=unrelated.invalid','-addext','subjectAltName=DNS:unrelated.invalid','-keyout',str(otherkey),'-out',str(othercert)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 results={}
 for name,pin,trust,expected in [('self_signed_untrusted',None,False,False),('explicit_pin',digest,False,True),('wrong_pin','0'*64,False,False),('trusted_ca',None,True,True),('trusted_wrong_identity',None,True,False)]:
  listener=socket.socket();listener.bind(('127.0.0.1',0));listener.listen();listener.settimeout(8)
  observed=threading.Event();done=threading.Event()
  activecert,activekey=(othercert,otherkey) if name=='trusted_wrong_identity' else (cert,key)
  ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);ctx.load_cert_chain(activecert,activekey);ctx.minimum_version=ssl.TLSVersion.TLSv1_2
  def server():
   try:
    c,_=listener.accept();c.settimeout(3)
    with ctx.wrap_socket(c,server_side=True) as s:
     s.settimeout(3)
     if b'login' in s.recv(65536):observed.set()
   except (OSError,ssl.SSLError):pass
   finally:done.set()
  thread=threading.Thread(target=server,daemon=True);thread.start()
  pool={'url':'127.0.0.1:'+str(listener.getsockname()[1]),'user':'test','pass':'test','algo':'rx/0','tls':True,'keepalive':False}
  if pin:pool['tls-fingerprint']=pin
  cfg=p/'config.json';cfg.write_text(json.dumps({'autosave':False,'background':False,'colors':False,'donate-level':0,'cpu':False,'cuda':False,'opencl':False,'pools':[pool]}))
  env=dict(os.environ)
  if trust:env['SSL_CERT_FILE']=str(activecert)
  else:env.pop('SSL_CERT_FILE',None)
  with open(p/(name+'.log'),'w') as log:
   proc=subprocess.Popen([binary,'-c',str(cfg),'--no-cpu'],env=env,stdout=log,stderr=log)
   try:
    assert done.wait(10),(name+' server timed out',proc.poll(),(p/(name+'.log')).read_text())
    assert observed.is_set()==expected,(name,(p/(name+'.log')).read_text())
    assert proc.poll() is None,name+' miner exited'
    results[name]=True
   finally:
    proc.terminate()
    try:proc.wait(timeout=5)
    except subprocess.TimeoutExpired:proc.kill();proc.wait()
    listener.close();thread.join(timeout=1)
 print(json.dumps(results))
