#!/usr/bin/env python
# coding: utf-8

# In[2]:


import pickle
import pandas as pd
import numpy as np
from datetime import time


# In[3]:


def hour_min(t):
    #Takes time in minutes and returns hours and minutes as int format
    h = int(t/60) 
    m = t%60
    return str(h)+":"+str(m)


# In[4]:


#make a class of flight related data
class flight:
    'A class of flights with attributes flight no, orig station, origin_time, dest station, dest_time, duration'
    def __init__(self, num, aircraft, orig, dest, dep, arr):
        self.num = num
        self.aircraft = aircraft
        self.orig = orig
        self.dest = dest
        self.dep = dep
        self.arr = arr
        self.dur = arr.hour*60+arr.minute - (dep.hour*60+dep.minute)
        self.dep = self.dep.hour*60 + self.dep.minute
        if self.dur<0:
            self.dur+=1440
            self.arr = (self.arr.hour+24)*60 + self.arr.minute
        else:
            self.arr = self.arr.hour*60 + self.arr.minute
        
    def display(self):
        print("This is flight number-%d, aircraft=%s, Start-%s, End-%s, Dep-%s, arrival-%s, flight duration=%d minutes"%(self.num,          self.aircraft, self.orig, self.dest, hour_min(self.dep), hour_min(self.arr), self.dur))


# In[5]:


class maintenance:
    '''A class of maintenance with the attributes '''
    def __init__(self, ind, aircraft, airport, main_type, start, end):
        self.ind = ind
        self.aircraft = aircraft
        self.airport = airport.split()
        self.main_type = main_type
        self.start = start.hour*60+start.minute
        self.end = end.hour*60+end.minute
        
        
    def display(self):
        print("This is maintenance number-%d, aircraft=%s airport-%s, type:%s, start-%d, end-%d"%(self.ind, self.aircraft,        str(self.airport), self.main_type, self.start,  self.end))


# In[6]:


class NOTAM:
    '''A class of maintenance with the attributes '''
    def __init__(self, ind, airport, main_type, start, end):
        self.ind = ind
        self.airport = airport
        self.start = start.hour*60+start.minute
        self.end = end.hour*60+end.minute
        
        
    def display(self):
        print("This is NOTAM number-%d, airport-%s, start-%d, end-%d"%(self.ind, self.airport,                                                self.start,  self.end))


# In[7]:


#make a class of aircraft related data
class aircraft:
    '''A class of aircrafts with the attributes aircraft number, aircraft type,
    aircraft start available airport, start available time'''
    def __init__(self, ind, model_type, start_airport, start_time):
        self.ind = ind
        self.model_type = model_type
        self.start_time = start_time
        self.start_airport = start_airport
        
    def display(self):
        print("This is aicraft number-%d, model type-%s, start-%d, start station-%s"%(self.ind, self.model_type,                                                self.start_time, self.start_airport))


# In[8]:


#Make a class of scheduled maintenance 
class penalty:
    '''A class of penalty with the attributes'''
    def __init__(self, ind, flight, cancel_cost, per_hour_delay_cost):
        self.ind = ind
        self.flight = flight
        self.cancel_cost = cancel_cost
        self.per_hour_delay_cost = per_hour_delay_cost
        
    def display(self):
        print("This is penalty number-%d, flight-%s, cancel cost-%d, per hour delay cost-%d"%(self.ind, self.flight,                                                self.cancel_cost, self.per_hour_delay_cost))


# In[9]:


class clubbing:
    '''A class of possible clubbing of flights'''
    def __init__(self, ind, f1, f2, dep, arr, cost):
        self.ind = ind
        self.f1 = flight_obj_dict[f1]
        self.f2 = flight_obj_dict[f2]
        self.dep = dep.hour*60+dep.minute
        self.arr = arr.hour*60+arr.minute
        self.dur = self.arr - self.dep
        self.cost = cost


# In[10]:


#Reading the data of flight and saving as a dictionary of key=flight no and value 
# df_schedule = pd.read_excel("ML instances/Sample 2a/Flight Schedule 8 Nov.xlsx")
df_schedule = pd.read_excel("Input Files/Sample 2a/Flight Schedule 4 Nov.xlsx")
df_schedule = df_schedule[['TABBID','TAIL', 'DEP', 'ARR', 'RTDIST', 'RTAIST' ]]
#df_schedule = df_schedule[~df_schedule.RTD.str.contains("01-JUN")]
#df_schedule = df_schedule[~df_schedule.TAIL.str.contains("VTAIW")]
#df_schedule = df_schedule[~df_schedule.TAIL.str.contains("VTAIZ")]
flight_list = df_schedule.values.tolist()
for f in range(len(flight_list)):
    flight_list[f][4] = time(hour=int(str(flight_list[f][4])[12:14]), minute = int(str(flight_list[f][4])[15:17]))
    flight_list[f][5] = time(hour=int(str(flight_list[f][5])[12:14]), minute = int(str(flight_list[f][5])[15:17]))
flight_obj_dict = {}
tails = []
for f in flight_list:
    flight_obj_dict[f[0]]=flight(*f)
    #Update tail list
    if f[1] not in tails:
        tails.append(f[1])
flight_obj_dict[flight_list[0][0]].display()
print("Length of dict keys:",len(list(flight_obj_dict.keys())))
with open("Preprocessed Objects/Sample 1/flight_dict", "wb") as file:
    pickle.dump(flight_obj_dict, file)


# In[11]:


#flight_obj_dict[3638].display()


# In[12]:


#flight_obj_dict[3514].display()


# In[13]:


len(list(flight_obj_dict.keys()))


# In[15]:


#Reading the data of maintenance and saving the objects in a dictionary
# df_maint = pd.read_excel("ML instances/Sample 2a/MaintenaneSchedule2June.xlsx") 
df_maint = pd.read_excel("Input Files/Sample 2a/MaintenaneSchedule2June.xlsx")
df_maint=df_maint.dropna()
maint_list=df_maint.values.tolist()
maint_obj_dict = {}
for m in maint_list:
    maint_obj_dict[m[1]]=maintenance(*m)
#maint_obj_dict['VTEXJ'].display()
with open("Preprocessed Objects/Sample 1/maint_dict", "wb") as file:
    pickle.dump(maint_obj_dict, file)


# In[14]:
# compat = pd.read_excel("ML instances/Sample 2a/aircraft_airport_compatibility.xlsx")
compat = pd.read_excel("Input Files/Sample 2a/aircraft_airport_compatibility.xlsx")
#Reading the data of NOTAMs and saving the objects in a dictionary
# df_NOTAM = pd.read_excel("ML instances/Sample 2a/Notam_airportClosure.xlsx")
df_NOTAM = pd.read_excel("Input Files/Sample 2a/Notam_airportClosure.xlsx")
df_NOTAM = df_NOTAM.dropna()
notam_list = df_NOTAM.values.tolist()
notam_obj_dict = {}
for n in notam_list:
    notam_obj_dict[n[1]] = NOTAM(*n)
with open("Preprocessed Objects/Sample 1/notam_dict", "wb") as file:
    pickle.dump(notam_obj_dict, file)


# In[15]:


#notam_obj_dict['LKO'].display()


# In[20]:


#Reading the data of aircrafts and the starting available time
# df_start = pd.read_excel("ML instances/Sample 2a/StartAvailable.xlsx")
df_start = pd.read_excel("Input Files/Sample 2a/StartAvailable.xlsx")
df_start = df_start.dropna()
start_list = df_start.values.tolist()
start_obj_dict = {}
for s in start_list:
    start_obj_dict[s[1]] = aircraft(*s)

#First Flight of Aircraft c: Fc[c]
Fc={}
for c in tails:
    Fsc=[]
    for f in flight_obj_dict.keys():
        if flight_obj_dict[f].aircraft == c:
            Fsc.append(f)
    Fc[c] = min(Fsc,key = lambda f:df_schedule.loc[df_schedule.TABBID==f, 'RTDIST'].values)
ct = len(list(start_obj_dict.keys()))
#Update dictionary of start time of every aircraft
for c in tails:    
    if c not in list(start_obj_dict.keys()):
        #start_obj_dict[c] = aircraft(ct, c, flight_obj_dict[Fc[c]].orig, flight_obj_dict[Fc[c]].dep)
        start_obj_dict[c] = aircraft(ct, c, flight_obj_dict[Fc[c]].orig, 60)
#start_obj_dict['VTXET'].display()
with open("Preprocessed Objects/Sample 1/start_dict", "wb") as file:
    pickle.dump(start_obj_dict, file)


# In[21]:


#Reading the data of penalties
df_pen = pd.read_excel("Input Files/Sample 2a/Penalties.xlsx")
df_pen = df_pen.dropna()
pen_list = df_pen.values.tolist()
pen_obj_dict = {}
for p in pen_list:
    pen_obj_dict[p[0]] = penalty(*p)
with open("Preprocessed Objects/Sample 1/penalty_dict", "wb") as file:
    pickle.dump(pen_obj_dict, file)


# In[24]:


#-----Make a dictionary of starting flights for each airport
airport=[]
for i in flight_obj_dict.keys():
    if flight_obj_dict[i].orig not in airport:
        airport.append(flight_obj_dict[i].orig)
    if flight_obj_dict[i].dest not in airport:
        airport.append(flight_obj_dict[i].dest)
startflights = {a:[] for a in airport}
for f in flight_obj_dict.values():
    if f.orig in list(startflights.keys()):
        startflights[f.orig].append(f)
    else:
        startflights[f.orig] = [f]
print(len(list(startflights.keys())))
#print("and start time of VTICG=",start_obj_dict['VTICG'].start_time)


# In[25]:


#Reading the data of clubbings and saving the objects in a dictionary
# df_club = pd.read_excel("ML instances/Sample 2a/Clubbing.xlsx") 
df_club = pd.read_excel("Input Files/Sample 2a/Clubbing.xlsx")
df_club = df_club.dropna()
club_list = df_club.values.tolist()
start_club = {a:[] for a in airport}
for c in club_list:
    start_club[flight_obj_dict[c[1]].orig].append(clubbing(*c))
with open("Preprocessed Objects/Sample 1/start_club_dict", "wb") as file:
    pickle.dump(start_club, file)


# In[26]:


class lof:
    'A class of route with attributes flights and available time after the end flight'
    def __init__(self, flights, avail_time_end, port_end, cost, inf):
        self.flights= flights
        self.avail_time_end=avail_time_end
        self.port_end=port_end
        self.cost=cost
        self.red_cost=0
        self.info = inf
        
    def extend(self, F_added):
        L=[]            #defining a list of LOFs
        for f in F_added:
            l=lof(self.flights+[f[0]], f[1], f[2])
            L.append(l)
        return L
    
    def display(self):
        print(self.info)

        
    def is_f(self, f):
        for i in self.flights:
            if i!='m' and f.num == i.num:
                return 1
        return 0
    
    def is_p(self, p):
        if p==self.port_end:
            return 1
        else:
            return 0
        
    def calc_red(self,dual1, dual2_, dual3):
        dual_sum=0
        for f in self.flights:
            if f!= 'm':
                dual_sum = dual_sum + dual1[f.num]
        dual_sum = dual_sum + dual2_
        dual_sum = dual_sum + dual3[self.port_end]
        self.red_cost = self.cost - dual_sum
        return self.red_cost


# In[27]:



#Dictionary of flights of every aircraft
flights = {}
for c in start_obj_dict.keys():
    Lc=[]
    for f in flight_obj_dict.keys():
        if flight_obj_dict[f].aircraft == c:
            Lc.append(f)
    Lc.sort(key = lambda f:df_schedule.loc[df_schedule.TABBID==f, 'RTDIST'].values)
    flights[c]=Lc
print(flights)


# In[28]:


#Run this cell to store initial line of flights for every aircraft and its cost
Pos_lof_c = {}
mark_c = [] # mark aircraft with recovery by delay not possible
for c in start_obj_dict.keys():
    l = lof([], start_obj_dict[c].start_time, start_obj_dict[c].start_airport, 0, "")
    
    '''

    first_avail_t = start_obj_dict[c].start_time + flight_obj_dict[flights[c][0]].dur + 30  
    if first_avail_t-flight_obj_dict[flights[c][0]].arr-30>0:
        l = lof([flight_obj_dict[flights[c][0]]], first_avail_t, flight_obj_dict[flights[c][0]].dest, \
                20*(first_avail_t-flight_obj_dict[flights[c][0]].arr-30),\
               str(flights[c][0])+" "+ flight_obj_dict[flights[c][0]].orig+" "+flight_obj_dict[flights[c][0]].dest+ " "\
                +hour_min(first_avail_t - flight_obj_dict[flights[c][0]].dur - 30)+" "+\
                hour_min(first_avail_t-30))
    else:
        l = lof([flight_obj_dict[flights[c][0]]], flight_obj_dict[flights[c][0]].arr+30,\
                flight_obj_dict[flights[c][0]].dest, 0,\
               str(flights[c][0])+" "+flight_obj_dict[flights[c][0]].orig+" "+\
                flight_obj_dict[flights[c][0]].dest+ " "+ hour_min(flight_obj_dict[flights[c][0]].dep)+" "+\
                hour_min(flight_obj_dict[flights[c][0]].arr))'''
    
    for f in flights[c][:]:
        if c in list(maint_obj_dict.keys()) and l.avail_time_end+180>maint_obj_dict[c].start and 'm' not in l.flights and        l.port_end in maint_obj_dict[c].airport:
            l = lof(l.flights+['m'],  maint_obj_dict[c].end, l.port_end, l.cost,                       l.info+"\n Maintenance:"+str(maint_obj_dict[c].end-maint_obj_dict[c].start)+" min")
        max_time=l.avail_time_end + flight_obj_dict[f].dur + 30 if l.avail_time_end>flight_obj_dict[f].dep else flight_obj_dict[f].arr+30
        if l.port_end in list(notam_obj_dict.keys()):
            if max_time-(flight_obj_dict[f].dur + 30)>=notam_obj_dict[l.port_end].start and max_time-(flight_obj_dict[f].dur + 30)<=notam_obj_dict[l.port_end].end:
                max_time = notam_obj_dict[l.port_end].end + flight_obj_dict[f].dur + 30
        if flight_obj_dict[f].dest in list(notam_obj_dict.keys()):
            if l.avail_time_end>flight_obj_dict[f].dep:
                if l.avail_time_end+flight_obj_dict[f].dur>=notam_obj_dict[flight_obj_dict[f].dest].start and l.avail_time_end+flight_obj_dict[f].dur<=notam_obj_dict[flight_obj_dict[f].dest].end:
                    t_av = notam_obj_dict[flight_obj_dict[f].dest].end + 30
                    if t_av>max_time:
                        max_time=t_av
            else:
                if flight_obj_dict[f].arr>=notam_obj_dict[flight_obj_dict[f].dest].start and flight_obj_dict[f].arr<=notam_obj_dict[flight_obj_dict[f].dest].end:
                    t_av = notam_obj_dict[flight_obj_dict[f].dest].end + 30
                    if t_av>max_time:
                        max_time=t_av
        if max_time-30>27*60:
            mark_c.append(c)
            break
        l=lof(l.flights+[flight_obj_dict[f]], max_time, flight_obj_dict[f].dest,              l.cost + 20*(max_time-flight_obj_dict[f].arr-30),               l.info + "\n"+str(f)+" "+flight_obj_dict[f].orig+" "+              flight_obj_dict[f].dest+" "+hour_min(max_time - flight_obj_dict[f].dur - 30)+" "+                hour_min(max_time-30))
    if c not in mark_c:
        Pos_lof_c[c]=[l]


# In[29]:


#Pos_lof_c['VTAYA']  = [lof([], 720, 'MAA', 28800*4)]
for c in mark_c:
    Pos_lof_c[c] = [lof([], start_obj_dict[c].start_time, start_obj_dict[c].start_airport, 28800*4, " ")]


# In[30]:


with open("Preprocessed Objects/Sample 1/initial_lof_dict", "wb") as file:
    pickle.dump(Pos_lof_c, file)
for c in start_obj_dict.keys():
    print(c,"=",Pos_lof_c[c][0].cost, end=" / ")


# In[ ]:




