/*
 * Copyright (C) 2020 Michal Kalewski <mkalewski at cs.put.poznan.pl>
 * Course-provided; modified in this repository: error checks on every ioctl,
 * English comments.
 *
 * Lists the interfaces that have an IPv4 address, with MAC and address: ifinfo
 *
 * SIOCGIFCONF fills a caller-supplied buffer with one struct ifreq per IPv4
 * address and does not say whether the buffer was big enough, so the buffer
 * grows until the kernel leaves part of it unused.
 */

#include <arpa/inet.h>
#include <linux/if.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

static struct ifconf getifreqs(int sfd)
{
  struct ifconf ifc;
  for (int len = 8 * (int)sizeof(struct ifreq);; len *= 2) {
    ifc.ifc_len = len;
    ifc.ifc_buf = calloc(1, len);
    if (ifc.ifc_buf == NULL || ioctl(sfd, SIOCGIFCONF, &ifc) < 0) {
      perror("SIOCGIFCONF");
      exit(1);
    }
    if (ifc.ifc_len < len)    /* space left over: nothing was cut off */
      return ifc;
    free(ifc.ifc_buf);
  }
}

static void ifsinfo(int sfd, struct ifconf ifc)
{
  for (char *ptr = ifc.ifc_buf; ptr < ifc.ifc_buf + ifc.ifc_len; ptr += sizeof(struct ifreq)) {
    struct ifreq *ifr = (struct ifreq *)ptr;
    printf("%s\t", ifr->ifr_name);

    if (ioctl(sfd, SIOCGIFHWADDR, ifr) >= 0) {
      const unsigned char *mac = (unsigned char *)ifr->ifr_hwaddr.sa_data;
      printf("mac:%02X:%02X:%02X:%02X:%02X:%02X\t", mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]);
    } else {
      printf("mac:N/A\t");
    }

    if (ioctl(sfd, SIOCGIFADDR, ifr) >= 0) {
      struct sockaddr_in *addr_in = (struct sockaddr_in *)&ifr->ifr_addr;
      printf("inet_addr:%s\n", inet_ntoa(addr_in->sin_addr));
    } else {
      printf("inet_addr:N/A\n");
    }
  }
}

int main(void)
{
  int sfd = socket(PF_INET, SOCK_DGRAM, 0);
  if (sfd < 0) {
    perror("socket");
    return EXIT_FAILURE;
  }
  struct ifconf ifc = getifreqs(sfd);
  ifsinfo(sfd, ifc);
  free(ifc.ifc_buf);
  close(sfd);
  return EXIT_SUCCESS;
}
