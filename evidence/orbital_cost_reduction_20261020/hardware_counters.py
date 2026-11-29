"""User-space cycles and instructions summed over every existing process thread."""
import ctypes,os,struct,fcntl
from pathlib import Path
class HardwareCounters:
 def __init__(self):
  self.libc=ctypes.CDLL(None,use_errno=True);self.groups={}
  self.sync_threads()
 def sync_threads(self):
  self.tids={int(p.name) for p in Path('/proc/self/task').iterdir()}
  for tid in self.tids-self.groups.keys():
   fds=[]
   for config in [0,1]:
    attr=ctypes.create_string_buffer(128)
    # PERF_TYPE_HARDWARE; GROUP + TOTAL_TIME_ENABLED + TOTAL_TIME_RUNNING.
    # disabled, exclude_kernel, exclude_hv. No sampling, no process attachment.
    struct.pack_into('IIQQQQQ',attr,0,0,128,config,0,0,11,1|(1<<5)|(1<<6))
    fd=self.libc.syscall(298,ctypes.byref(attr),tid,-1,fds[0] if fds else -1,0)
    if fd<0:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
    fds.append(fd)
   self.groups[tid]=fds
 def start(self):
  self.sync_threads()
  for leader,_ in self.groups.values():
   fcntl.ioctl(leader,0x2403,1);fcntl.ioctl(leader,0x2400,1)
 def stop(self):
  for leader,_ in self.groups.values():fcntl.ioctl(leader,0x2401,1)
  cycles=instructions=0.;maxscale=1.
  for leader,_ in self.groups.values():
   nr,enabled,running,c,i=struct.unpack('QQQQQ',os.read(leader,40));assert nr==2
   if running:
    scale=enabled/running;maxscale=max(maxscale,scale);cycles+=c*scale;instructions+=i*scale
   else:assert c==i==0
  return {'cycles':cycles,'instructions':instructions,'counter_max_scale':maxscale,'counter_threads':len(self.tids),'counter_coverage_valid':self.tids=={int(p.name) for p in Path('/proc/self/task').iterdir()}}
